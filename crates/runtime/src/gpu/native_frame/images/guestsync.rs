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
//! G487 carry (live: `stand.carry` set, `stand.on` unset; N4): a buffer reader is never refused for the metadata of a surface or for a guest layout
//! the engine cannot name. The metadata (an HTILE range, the last bound DCC range of a colour surface) of a surface whose newest bytes are the engine's
//! image answers keys uncompressed, every byte 0xFF (`key_spans`, `serve_keys`; Mesa `DCC_UNCOMPRESSED`, `metastate::dcc_uncompressed`; an HTILE
//! word of all ones has zmask 0xF and smem 3, `metastate::htile_uncompressed`): the data the sync gives is plain, so the keys say so. No
//! encoding is made and no GPU output is read by the CPU. A layer whose guest layout cannot be named (`image_guest_layout_unknown`,
//! `image_guest_format`) is the memory as the game holds it (`Verdict::AsIs`), counted. Strict and replay answers are unchanged.
//!
//! N4b, the same rule for the rest of what stopped a buffer reader for a missing proof or a missing device route (the reader runs, the memory is the game's
//! own bytes, every one counted by its reason): a volume with a mip tail gives its non-tail levels from the image and its tail levels as the memory holds
//! them (`GUEST_VOLUME_TAIL_AS_IS`: the kernel's volume words have no room for tail coordinates); a layer is the image's when at least one level of it is
//! proven and held, and a level nothing proved is the memory's (`GUEST_CONTENTS_UNPROVEN_AS_IS`; `image_contents_unproven`, `texture_view_unfilled`); a depth
//! plane with no guest layout or no proof, a stencil plane the engine cannot lay out, a multisampled layer the device has no route for, and a device without
//! the tile or depth word kernel are the memory as it is (`GUEST_DEPTH_UNSERVED_AS_IS`, `GUEST_MSAA_ROUTE_AS_IS`, `GUEST_NO_KERNEL_AS_IS`). Cost under
//! carry: per layer judged one test per level up to the first the image gives, per synced layer one test per level; nothing under strict.
//!
//! Cost. The queries are one sorted lookup per buffer reader (the registry's index is built again only when a surface came or went)
//! and, for each surface that meets the range, per layer one walk of the arena's stamped writes inside the layer. A sync costs, per
//! layer, one copy and one dispatch per mip, two global barriers per sync call, and a device staging buffer of the layers' bytes held to
//! the frame's fence: about 3 times the layers' bytes moved (image read, rows written and read, guest bytes written).

use super::*;
use super::refill::heldlevels;

#[path = "fresh.rs"]
pub(super) mod fresh;

#[path = "transfer_plan.rs"]
mod transfer_plan;

/// G487 carry: the owed-read note (`stand_in:guest_layout_as_is`, beside `read_before_write`) of a layer the sync gave as the memory holds it.
pub const GUEST_LAYOUT_AS_IS: &str = "guest_layout_as_is";
/// G487 carry (N4b): a layer, or a level of one, whose contents nothing proved (`image_contents_unproven`, `texture_view_unfilled`) is the game's memory as it
/// is, counted unproven. The engine's image is never given for a level it cannot prove.
pub const GUEST_CONTENTS_UNPROVEN_AS_IS: &str = "guest_contents_unproven";
/// G487 carry (N4b): a layer the engine holds no guest depth plane of (`image_guest_depth_unserved`: a stencil plane, a packed 24 bit depth, a depth plane
/// whose proof is missing) is the game's memory as it is, counted.
pub const GUEST_DEPTH_UNSERVED_AS_IS: &str = "guest_depth_unserved";
/// G487 carry (N4b): a multisampled layer the device offers no route for (`image_msaa_storage`, `image_msaa_depth`: no storage view, no attachment pass, no
/// depth copy) is the game's memory as it is, counted.
pub const GUEST_MSAA_ROUTE_AS_IS: &str = "guest_msaa_route_none";
/// G487 carry (N4b): the tail mips of a volume have no device kernel form (`NativeLayout::device_words`: the kernel's volume words have no room for the tail
/// coordinates), so those levels are the game's memory as it is, counted; every other level of the volume is the image's.
pub const GUEST_VOLUME_TAIL_AS_IS: &str = "guest_volume_tail";
/// G487 carry (N4b): the device cannot run the kernel a layer's export needs (the tile kernel, the depth word kernel, or a layout the kernel's words cannot
/// take): the layer is the game's memory as it is, counted. A device fact, never a card.
pub const GUEST_NO_KERNEL_AS_IS: &str = "guest_no_kernel";
/// G487 carry: the layers given as the memory holds them (`Verdict::AsIs`) since boot. For the status row.
pub static CARRY_LAYERS_AS_IS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// G487 carry (N4b): the levels of a synced layer left as the memory holds them (tail mips of a volume, levels nothing proved, a layout the kernel cannot
/// take) since boot. For the status row.
pub static CARRY_LEVELS_AS_IS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// G487 carry: the metadata ranges answered keys uncompressed (`serve_keys`) since boot. For the status row.
pub static CARRY_KEYS_SERVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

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

#[derive(Clone, Copy)]
struct ArenaMirror {
    image: vk::Image,
    image_stamp: u64,
    fill_stamp: u64,
    /// The recording of the fill's own derived clear of an existing image (`publish_fill`): the one colour producer the cell may name.
    /// None: a creation clear, which names none.
    transfer: Option<u64>,
    /// The map generation the cell was proven bound and mapped under (`mapped_cell_epoch`), for a sparse or dense owner; None for a plain one.
    mapped: Option<u64>,
}

/// The sorted index of the surfaces' guest ranges.
#[derive(Default)]
pub(super) struct Homes {
    // Receipts keyed by the shared image/arena write clock. Rebuilding the
    // geometry index leaves these alone. A flip or unknown writer drops them.
    fills: BTreeMap<u64, issue::seam::RecordedFill>,
    mirrors: BTreeMap<(u64, u32), ArenaMirror>,
    reset: u64,
    epoch: u64,
    built: bool,
    /// (first byte, end, base of the surface), sorted.
    spans: Vec<(u64, u64, u64)>,
    /// The greatest end among `spans[..=i]`: a backward scan from a position stops when it reaches no further than the query.
    reach: Vec<u64>,
    /// (first byte, end, whether it is metadata, base of the owning surface), sorted: a stencil plane (not metadata) or an HTILE buffer.
    aux: Vec<(u64, u64, bool, u64)>,
    aux_reach: Vec<u64>,
}

impl Homes {
    pub(super) fn recorded_fill(&self, stamp: u64) -> Option<issue::seam::RecordedFill> {
        self.fills.get(&stamp).copied()
    }

    pub(super) fn remember_fill(&mut self, stamp: u64, fill: issue::seam::RecordedFill) {
        if self.fills.len() >= 4096 { self.fills.pop_first(); }
        self.fills.insert(stamp, fill);
    }

    fn forget_mirrors(&mut self, base: u64) {
        if self.mirrors.is_empty() { return; }
        // At most CELL_LIMIT individual origins and one whole-array entry.
        while let Some((&key, _)) = self.mirrors.range((base, 0)..=(base, u32::MAX)).next() {
            self.mirrors.remove(&key);
        }
    }
}

#[cfg(test)]
impl Homes {
    pub(super) fn assert_cold(&self) {
        let Self { fills, mirrors, reset, epoch, built, spans, reach, aux, aux_reach } = self;
        assert!(fills.is_empty() && mirrors.is_empty() && *reset == 0);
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
    /// G487 carry: the engine cannot give this layer's guest bytes (its guest layout cannot be named, its contents are unproven, the device has no route or
    /// kernel for it), so the memory as the game holds it is the layer's (the sync gives nothing and counts it by the reason, `note_layer_as_is`). Only under
    /// carry; strict gives `Refuse` of the refusal's name.
    AsIs(&'static str),
}

/// Context for the layer sync of an image refill, apart from stencil write-back.
#[derive(Clone, Copy, Debug)]
pub(super) struct RefillSync {
    pub(super) target: u64,
    pub(super) alias_only: bool,
}

/// A valid alias debt limits foreign write-back sources to the bytes the refill is owed.
#[derive(Clone, Copy)]
struct RefillWriters<'a> {
    target: u64,
    spans: &'a [(u64, u64, u64)],
}

impl RefillWriters<'_> {
    fn includes(self, source: u64, start: u64, end: u64) -> bool {
        source == self.target || self.spans.iter().any(|&(a, z, writer)| writer == source && a < end && start < z)
    }
}

/// The destination's logical byte positions that an image write-back can supply, and
/// those that lie in its guest padding. Diagnostic only. This says nothing about the
/// provenance of any covered texel or the value of padding.
fn refill_writeback_coverage(writer: &Entry, dst: &Entry, mip: u32, layer: u32, clip: GuestRange) -> Option<(usize, usize)> {
    let writer_cells = writer.cells_meeting(&[(clip.base, clip.base.checked_add(clip.len)?)])?;
    let writer_bytes = diagnostic_logical_bytes(writer, writer_cells, clip)?;
    let dst_bytes = diagnostic_logical_bytes(dst, [(mip, layer)], clip)?;
    let (mut supplied, mut padding) = (0, 0);
    for (src, dst) in writer_bytes.into_iter().zip(dst_bytes) {
        if dst {
            supplied += usize::from(src);
            padding += usize::from(!src);
        }
    }
    Some((supplied, padding))
}

/// Visit only the texels (or compressed storage elements) that a Vulkan image
/// copy returns. The bounded work runs only after a dump-enabled refusal.
fn diagnostic_logical_bytes(e: &Entry, cells: impl IntoIterator<Item = (u32, u32)>, clip: GuestRange) -> Option<Vec<bool>> {
    if e.aspect != vk::ImageAspectFlags::COLOR || e.samples != 1 || e.volume || clip.len > 4 << 20 {
        return None;
    }
    let layout = e.layout.as_ref().ok()?;
    if layout.msaa.is_some() || layout.thick.is_some() {
        return None;
    }
    let (base, _) = e.range?;
    let end = clip.base.checked_add(clip.len)?;
    let mut mask = vec![false; usize::try_from(clip.len).ok()?];
    let elem_bytes = 1u64 << layout.elem_log2;
    let mut elements = 0u64;
    for (mip, layer) in cells {
        let m = layout.mips.get(mip as usize)?;
        elements = elements.checked_add(u64::from(m.width) * u64::from(m.height))?;
        if elements > 4 << 20 {
            return None;
        }
        for y in 0..m.height {
            for x in 0..m.width {
                let at = base.checked_add(layout.offset(mip as usize, layer, x, y))?;
                let (a, z) = (at.max(clip.base), at.checked_add(elem_bytes)?.min(end));
                if a < z {
                    mask[(a - clip.base) as usize..(z - clip.base) as usize].fill(true);
                }
            }
        }
    }
    Some(mask)
}

/// The parts of the layer `range` (offsets in it) that buffer writes newer than the image's own did not touch: `theirs` are those writes'
/// parts, sorted, merged and cut to the layer. The whole layer when there are none.
pub(super) fn owned_parts(range: GuestRange, theirs: &[(u64, u64)]) -> Vec<(u64, u64)> {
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
    pub(super) fn lifetime_metadata_fill(
        &self, bytes: GuestRange,
    ) -> Result<Option<issue::seam::RecordedFill>, &'static str> {
        let end = super::super::resource::checked_end(bytes)?;
        let fill = match self.refills.meta.find(bytes.base, end) {
            metaclear::Found::None => return Ok(None),
            metaclear::Found::Partial(_) => return Err(name::TEXTURE_DCC_FILL_PARTIAL),
            metaclear::Found::Whole(fill) if (fill.lo, fill.hi) == (bytes.base, end) => fill,
            metaclear::Found::Whole(_) => return Err("resource_clear_fill_placement"),
        };
        let stamp = self.contents.ledger.homes.single_arena_stamp(bytes.base, end)
            .ok_or("resource_clear_producer_missing")?;
        let receipt = self.guest_reads.homes.lock().recorded_fill(stamp)
            .filter(|receipt| receipt.range == bytes && receipt.word == fill.word)
            .ok_or("resource_clear_producer_missing")?;
        Ok(Some(receipt))
    }

    /// `HashMap::insert` of a surface, noted for the registry's index.
    pub(super) fn surf_insert(&mut self, base: u64, e: Entry) -> Option<Entry> {
        self.arm_alias_writer(base, &e);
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
        if old.is_some() {
            self.guest_reads.homes.get_mut().forget_mirrors(base);
        }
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
            self.guest_reads.homes.get_mut().forget_mirrors(*base);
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
            let mut aux: Vec<_> = self.active.surfaces.iter().flat_map(|(owner, e)| {
                e.stencil.map(|(b, l)| (b, b.saturating_add(l), false, *owner))
                    .into_iter().chain(e.metadata_range().map(|(b, l)| (b, b.saturating_add(l), true, *owner)))
            }).collect();
            aux.sort_unstable();
            let mut end = 0;
            h.aux_reach = aux.iter().map(|&(_, hi, _, _)| {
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

    /// The stencil plane of the depth image whose stencil layers are being served (`Refill::sync_for` set by `alias/stencil.rs`, ALIAS-09b) when
    /// `r` lies inside it. The sync there moves the bytes other surfaces' writes left over the plane to the arena; the plane is the served
    /// image's own, which the fill that follows writes, so it is not an unserved auxiliary range or an uncovered image of that sync.
    fn own_stencil_of(&self, r: GuestRange) -> Option<GuestRange> {
        let s = self.own_stencil_plane(self.refills.refill.sync_for?)?;
        (r.base >= s.base && r.base.saturating_add(r.len) <= s.base.saturating_add(s.len)).then_some(s)
    }

    /// A refill can write back its own current colour texels across a lost stencil layer.
    /// Alias-only refills already clip competing writers by debt. A regular refill must
    /// also prove that no other held image can write over those bytes in the same sync.
    /// The lost stencil aspect itself is never copied or healed by this decision.
    fn refill_owns_stencil_overlap(
        &self, arena: &dyn Arena, r: GuestRange, owner: u64, refill: RefillSync,
        other_stencil_meets: impl FnOnce(u64, u64) -> bool,
    ) -> bool {
        use ash::vk::Handle as _;
        use super::ledger::homes::Home;

        let target = refill.target;
        let Some(e) = self.active.surfaces.get(&owner) else { return false };
        let Some(plane) = e.depth_layout.and_then(|d| d.stencil) else { return false };
        let Some((first, end)) = plane.layers_meeting(r) else { return false };
        if owner == target || e.samples != 1 || !plane.is_plain() || e.saved_gpu || e.stencil_hole
            || e.stencil != Some((plane.range().base, plane.range().len)) || end != first + 1
            || !self.aliases.stencil_marks.lost(owner, first, e.image.as_raw())
        {
            return false;
        }
        let Some(lr) = plane.layer_range(first) else { return false };
        let lo = r.base.max(lr.base);
        let hi = r.base.saturating_add(r.len).min(lr.base.saturating_add(lr.len));
        let debts = self.alias_record(target).map_or(&[][..], |rec| rec.alias.as_slice());
        if lo >= hi || (refill.alias_only && debts.is_empty()) || debts.iter().any(|&(a, z, _)| a < hi && lo < z) {
            return false;
        }
        let Some(dst) = self.active.surfaces.get(&target) else { return false };
        if dst.aspect != vk::ImageAspectFlags::COLOR || dst.volume || dst.samples != 1 || dst.levels != 1
            || dst.sparse.is_some() || dst.layout.is_err() || !dst.device_value.is_empty()
        {
            return false;
        }
        let Some((base, stride, layers)) = geometry(dst) else { return false };
        if stride != r.len || stride == 0 || r.base < base || (r.base - base) % stride != 0 {
            return false;
        }
        let layer = (r.base - base) / stride;
        if layer >= u64::from(layers.min(dst.layers)) { return false; }
        let layer = layer as u32;
        let ledger = &self.contents.ledger;
        let Some(&stamp) = ledger.latest_layer.get(&(target, layer)) else { return false };
        if dst.cell_span(0, layer) != Some((r.base, r.base.saturating_add(r.len)))
            || !ledger.is_recorded(target) || !ledger.level_recorded(target, 0, (layer, 1))
            || !arena.gpu_written_none_newer(GuestRange { base: lo, len: hi - lo }, stamp)
            || !ledger.homes.all_of(lo, hi, |h| *h == (Home::Cell { base: target, level: 0, layer }))
        {
            return false;
        }
        refill.alias_only || (!dst.compressed()
            && !self.over(lo, hi).into_iter().any(|base| base != target)
            && !other_stencil_meets(lo, hi)
            && self.layer_verdict_of(arena, target, dst, layer) == Verdict::Image)
    }

    /// The auxiliary memory of a surface that meets `r` and cannot be given, with the first byte it is named at: the metadata ranges (DCC and HTILE words,
    /// `image_guest_bytes_compressed`) unless the arena holds actual, ordered writes; a stencil plane by its layers' newest bytes (`alias/stencil_home.rs`, `image_guest_depth_unserved` where neither the
    /// arena's nor the aspect's can be given).
    fn auxiliary_meeting(&self, arena: &dyn Arena, r: GuestRange, refill: Option<RefillSync>) -> Option<(u64, &'static str)> {
        let stop = r.base.saturating_add(r.len);
        let own = self.own_stencil_of(r);
        let exempt = self.refills.refill.aux_exempt;
        // The index lock is not held while the planes are judged (the judging asks no index, but a lock held over it is a lock to forget).
        let hits: Vec<(u64, u64, bool, u64)> = {
            let h = self.index();
            let first = h.aux_reach.partition_point(|&end| end <= r.base);
            h.aux[first..].iter().take_while(|&&(a, ..)| a < stop).copied().collect()
        };
        hits.iter().copied().find_map(|(a, b, meta, owner)| {
            // The stencil plane being given the bytes of the layers that cover it (`images/alias/stencil.rs`, `images/alias/stencil_msaa.rs`) is not a refusal of that write back.
            if !meta && (own.is_some_and(|s| a == s.base && b == s.base.saturating_add(s.len)) || exempt == Some((a, b))) {
                return None;
            }
            if b <= r.base {
                return None;
            }
            if meta {
                // G487 carry: never a refusal. The keys of a surface the image holds newest are answered uncompressed (`key_spans`, `serve_keys`);
                // any other metadata is the memory as the game holds it.
                if self.carrying() {
                    return None;
                }
                let lo = a.max(r.base);
                let hi = b.min(stop);
                // An image clear cannot supply encoded metadata. These are actual buffer
                // writes from the game, checked only over the metadata portion of the read.
                let supplied = self.meta_supplied(arena, lo, hi);
                if !supplied {
                    self.note_guest_compressed("auxiliary_meeting", lo, Some(r));
                }
                (!supplied).then_some((lo, name::IMAGE_GUEST_BYTES_COMPRESSED))
            } else {
                if refill.is_some_and(|ctx| self.refill_owns_stencil_overlap(arena, r, owner, ctx, |lo, hi| {
                    hits.iter().any(|&(x, z, is_meta, base)| !is_meta && base != owner && x < hi && lo < z)
                })) {
                    return None;
                }
                let refusal = self.stencil_aux_refusal(arena, owner, r);
                if let Some((_, name::IMAGE_GUEST_DEPTH_UNSERVED)) = refusal && let Some(ctx) = refill {
                    self.trace_depth_failure("stencil_refill_range", false, || {
                        let (lo, hi) = (a.max(r.base), b.min(stop));
                        let homes = self.contents.ledger.homes.pieces(lo, hi);
                        let spans = self.alias_record(ctx.target).map_or(&[][..], |rec| rec.alias.as_slice());
                        let debts: Vec<_> = spans.iter().filter(|&&(x, z, _)| x < hi && lo < z).take(4).collect();
                        format!("target={:#x} owner={owner:#x} alias_only={} overlap={lo:#x}..{hi:#x} debts={debts:x?} total_debts={} homes={:x?} total_homes={}",
                            ctx.target, ctx.alias_only, spans.len(), &homes[..homes.len().min(4)], homes.len())
                    });
                }
                // G487 carry (N4b): a stencil plane the engine cannot lay out is the memory as the game holds it, counted by the sync (`carried_stencil`).
                if self.carrying() && matches!(refusal, Some((_, name::IMAGE_GUEST_DEPTH_UNSERVED))) {
                    return None;
                }
                refusal
            }
        })
    }

    /// Private color composition needs no auxiliary write or stencil source.
    pub(super) fn alias_transfer_aux_clear(&self, r: GuestRange) -> bool {
        let end = r.base.saturating_add(r.len);
        let index = self.index();
        let first = index.aux_reach.partition_point(|&end| end <= r.base);
        !index.aux[first..].iter().take_while(|&&(a, ..)| a < end).any(|&(_, b, ..)| r.base < b)
    }

    // G487 carry: `carrying()` (images/create.rs) is the one source of the fact.

    /// Whether the game's own ordered buffer writes (receipted fills) cover the metadata bytes `[lo, hi)` (`lo < hi`): the arena then holds the
    /// memory's keys, which an image clear cannot supply.
    fn meta_supplied(&self, arena: &dyn Arena, lo: u64, hi: u64) -> bool {
        let bytes = GuestRange { base: lo, len: hi - lo };
        self.contents.ledger.track && !D::SAVED_REPLAY
            && !arena.non_resident(bytes) && !arena.unordered_sparse_map(bytes, false)
            && !self.refills.voided.overlaps(lo, hi)
            && self.fill_cover_why(arena, lo, hi, 0).is_ok()
    }

    /// Whether some layer of the surface `e` at `base` has its newest bytes in the engine's image and the sync gives them plain: the blocks whose
    /// keys are answered uncompressed. Cost: one layer judgment per layer, to the first that is the image's.
    fn image_serves(&self, arena: &dyn Arena, base: u64, e: &Entry) -> bool {
        let Some((_, _, layers)) = geometry(e) else { return false };
        (0..layers).any(|l| self.layer_verdict(arena, base, e, l) == Verdict::Image)
    }

    /// G487 carry: the metadata ranges meeting `r` that are answered keys uncompressed: the HTILE of a depth surface (the plane index) and the last bound
    /// DCC range of a colour compressed surface in `over` (the surfaces whose data meet `r`, `metastate::meta_span`), whose newest bytes are the engine's
    /// image (`image_serves`) and which the game's own ordered buffer writes do not cover (`meta_supplied`). A piece is whole dwords inside the
    /// range it belongs to (the fill is by dwords); a range that is not dword aligned (no AMD layout gives one) is left as the memory holds it. Metadata of
    /// a surface the image does not hold newest is the memory as the game holds it. Empty unless carrying. Cost: one range scan of the plane index and one
    /// walk of `over`, and a layer judgment per surface whose metadata meets `r`.
    fn key_spans(&self, arena: &dyn Arena, r: GuestRange, over: &[u64]) -> Vec<GuestRange> {
        let mut spans = Vec::new();
        if !self.carrying() || r.len == 0 {
            return spans;
        }
        let stop = r.base.saturating_add(r.len);
        // The index lock is not held while the surfaces are judged (see `auxiliary_meeting`).
        let mut metas: Vec<(u64, u64, u64)> = {
            let h = self.index();
            let first = h.aux_reach.partition_point(|&end| end <= r.base);
            h.aux[first..].iter().take_while(|&&(a, ..)| a < stop).filter(|&&(_, b, meta, _)| meta && b > r.base).map(|&(a, b, _, owner)| (a, b, owner)).collect()
        };
        for &base in over {
            let Some(e) = self.active.surfaces.get(&base) else { continue };
            if e.aspect.contains(vk::ImageAspectFlags::COLOR) && e.compressed() && let Some((a, b)) = self.meta_span(base, e) && a < stop && r.base < b {
                metas.push((a, b, base));
            }
        }
        for (a, b, owner) in metas {
            let Some(e) = self.active.surfaces.get(&owner) else { continue };
            let (lo, hi) = (a.max(r.base), b.min(stop));
            if lo >= hi || !self.image_serves(arena, owner, e) || self.meta_supplied(arena, lo, hi) {
                continue;
            }
            let (lo, hi) = ((lo & !3).max(a), hi.saturating_add(3).min(u64::MAX - 3) & !3);
            let hi = hi.min(b);
            if lo >= hi || lo % 4 != 0 || hi % 4 != 0 {
                continue;
            }
            spans.push(GuestRange { base: lo, len: hi - lo });
        }
        spans
    }

    /// G487 carry: the keys `key_spans` names are written uncompressed (every byte 0xFF, `cp_fill`) into the arena's device copy, in the recorder's
    /// order, before the reader. Returns the ranges written. Err: the arena has no run for a range (nothing to write into).
    fn serve_keys(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        if !self.carrying() {
            return Ok(0);
        }
        let over = self.over(r.base, r.base.saturating_add(r.len));
        let spans = self.key_spans(io.arena, r, &over);
        for span in &spans {
            if io.arena.non_resident(*span) {
                return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
            }
            let buf = io.arena.locate(*span).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
            io.rec.cp_fill(buf, u32::MAX)?;
            let n = CARRY_KEYS_SERVED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if n < 16 {
                crate::info!("NFRAME LIVE guest_keys_uncompressed at={:#x}+{:#x}", span.base, span.len);
            }
        }
        Ok(spans.len() as u32)
    }

    /// A layer the engine cannot give the bytes of for a missing proof or a missing device route: strict refuses by `why`; under carry the memory as the game
    /// holds it is the layer's (`Verdict::AsIs(reason)`).
    fn unserved(&self, why: &'static str, reason: &'static str) -> Verdict {
        if self.carrying() { Verdict::AsIs(reason) } else { Verdict::Refuse(why) }
    }

    /// A layer whose guest layout the engine cannot name (`image_guest_layout_unknown`, `image_guest_format`): see [`Self::unserved`].
    fn layout_unnamed(&self, why: &'static str) -> Verdict {
        self.unserved(why, GUEST_LAYOUT_AS_IS)
    }

    /// The flag a caller of [`NativeImages::transfer_planner_carrying`] passes (`stand.carry` and not `stand.on`: the live store). The buffer readers' sync
    /// (`sync_to_arena_of`) does not build a transfer planner; it applies the same carry rules itself (`key_spans`, `Verdict::AsIs`). No other caller builds a
    /// planner for a buffer reader today (`record_initial_fill_transfer` fills images and stays strict); a caller that does passes this.
    #[allow(dead_code)]
    pub(in crate::gpu::native_frame) fn planner_carry(&self) -> bool {
        self.carrying()
    }

    /// A layer the sync gave as the memory holds it (`Verdict::AsIs(reason)`, asked by a real sync): one owed-read note of its command (`stand_in:<reason>`
    /// beside `read_before_write`, drained by the consumer's `take_stand_ins`), one count, and a plain line for the first 16. Cost: one push and one add.
    fn note_layer_as_is(&self, reason: &'static str, base: u64, start: u64) {
        self.owe_read(reason, start);
        let n = CARRY_LAYERS_AS_IS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if n < 16 {
            crate::info!("NFRAME LIVE {reason} surface={base:#x} layer_at={start:#x}");
        }
    }

    /// Levels of the synced layer at `start` that were left as the memory holds them (`reason`, the first one met): one owed-read note, one count of the
    /// layer's levels and a plain line for the first 16. Cost: one push and one add.
    fn note_levels_as_is(&self, reason: &'static str, base: u64, start: u64, levels: u64) {
        self.owe_read(reason, start);
        let n = CARRY_LEVELS_AS_IS.fetch_add(levels, std::sync::atomic::Ordering::Relaxed);
        if n < 16 {
            crate::info!("NFRAME LIVE {reason} surface={base:#x} layer_at={start:#x} levels={levels}");
        }
    }

    /// G487 carry: why level `level` of layer `layer` of the surface `e` at `base` is left as the memory holds it by a sync of the layer (None: the image's
    /// level is given). The levels of a volume's mip tail (no device kernel form), a level beyond the image's chain, and a level nothing proved (a view of it
    /// that is not proven, or one no upload and no command filled): the memory's own bytes, counted unproven. A level the image never held is not asked
    /// (`never_held_mask`). Cost: one `unproven_view` and one ledger lookup.
    fn carry_level_skip(&self, base: u64, e: &Entry, layout: &crate::gpu::native_frame::detile::NativeLayout, layer: u32, level: u32) -> Option<&'static str> {
        let Some(m) = layout.mips.get(level as usize).filter(|_| level < e.levels) else { return Some(GUEST_CONTENTS_UNPROVEN_AS_IS) };
        if layout.thick.is_some() && m.tail.is_some() {
            return Some(GUEST_VOLUME_TAIL_AS_IS);
        }
        if self.unproven_view(base, base, level, level, (layer, 1)).is_some()
            || !((e.filled.0..=e.filled.1).contains(&level) || self.contents.ledger.level_recorded(base, level, (layer, 1)))
        {
            return Some(GUEST_CONTENTS_UNPROVEN_AS_IS);
        }
        None
    }

    /// G487 carry: the verdict of a layer the image holds newest, level by level (`carry_level_skip`): the image's when some level it held is given, else the
    /// memory's as it is, by the reason of the first level left. Cost: one test per level up to the first given.
    fn carry_levels_verdict(&self, base: u64, e: &Entry, layout: &crate::gpu::native_frame::detile::NativeLayout, layer: u32, never: u32) -> Verdict {
        let mut first = None;
        for level in 0..layout.mips.len() as u32 {
            if heldlevels::in_mask(never, level) {
                continue;
            }
            match self.carry_level_skip(base, e, layout, layer, level) {
                None => return Verdict::Image,
                Some(why) => {
                    first.get_or_insert(why);
                }
            }
        }
        Verdict::AsIs(first.unwrap_or(GUEST_CONTENTS_UNPROVEN_AS_IS))
    }

    /// G487 carry: the stencil planes meeting `r` that the engine cannot lay out (`image_guest_depth_unserved` of `stencil_aux_refusal`), by the first byte of
    /// each: the memory as the game holds it is theirs, counted by the sync. Empty unless carrying. Cost: one plane index lookup, and per plane meeting `r`
    /// one `stencil_aux_refusal`.
    fn carried_stencil(&self, arena: &dyn Arena, r: GuestRange) -> Vec<u64> {
        if !self.carrying() || r.len == 0 {
            return Vec::new();
        }
        self.stencil_planes_meeting(r, true).into_iter().filter_map(|owner| match self.stencil_aux_refusal(arena, owner, r) {
            Some((at, name::IMAGE_GUEST_DEPTH_UNSERVED)) => Some(at),
            _ => None,
        }).collect()
    }

    /// The depth images (by base) whose stencil plane meets `r`, in the plane index's order. `skip_served`: less the plane being served by its own refill
    /// (`own_stencil_of`, `Refill::aux_exempt`: the sync there writes the bytes the fill is about to take). One lookup of the plane index.
    pub(super) fn stencil_planes_meeting(&self, r: GuestRange, skip_served: bool) -> Vec<u64> {
        let stop = r.base.saturating_add(r.len);
        let own = self.own_stencil_of(r);
        let exempt = self.refills.refill.aux_exempt;
        let h = self.index();
        let first = h.aux_reach.partition_point(|&end| end <= r.base);
        let mut out: Vec<u64> = Vec::new();
        for &(a, b, meta, owner) in h.aux[first..].iter().take_while(|&&(a, ..)| a < stop) {
            if meta || b <= r.base {
                continue;
            }
            if skip_served && (own.is_some_and(|s| a == s.base && b == s.base.saturating_add(s.len)) || exempt == Some((a, b))) {
                continue;
            }
            if !out.contains(&owner) {
                out.push(owner);
            }
        }
        out
    }

    pub(super) fn forget_dispatch_fills(&mut self) {
        if self.contents.ledger.track && !D::SAVED_REPLAY {
            let h = self.guest_reads.homes.get_mut();
            h.fills.clear();
            h.mirrors.clear();
            h.reset = issue::arena::write_stamp();
        }
    }

    pub(super) fn publish_fill(
        &mut self, io: &mut Io<'_>, r: GuestRange, word: u32, byte: Option<u8>, receipt: Option<issue::seam::RecordedFill>,
        regs: Option<super::metaclear::ClearRegs>,
    ) {
        let end = r.base.saturating_add(r.len);
        let receipt = receipt.filter(|_| self.contents.ledger.track && !D::SAVED_REPLAY);
        // An intervening writer makes the order ambiguous. Invalidate the old
        // fill, but never replace that writer's home with a stale receipt.
        if let Some(f) = receipt {
            let start = f.point.start.before;
            if f.at.cmd() != self.contents.ledger.cmd || f.range != r || f.word != word
                || byte.is_some_and(|b| u32::from_le_bytes([b; 4]) != word)
                || start <= self.guest_reads.homes.get_mut().reset
                || self.contents.ledger.homes.newest_stamp(r.base, end).is_some_and(|s| s >= start)
                || !io.arena.ordered_fill(f, r)
            {
                self.skipped_wrote(r, false, &[]);
                self.refill_mark(r);
                return;
            }
        }
        self.memory_written(r);
        let mut published = None;
        if let Some(f) = receipt
            && let Some(stamp) = self.contents.ledger.homes.single_arena_stamp(r.base, end)
            && stamp > f.point.start.before
        {
            let h = self.guest_reads.homes.get_mut();
            h.remember_fill(stamp, f);
            published = Some(stamp);
            // A derived image clear may change recordings. Publish this buffer
            // write while its original reservation still names the open batch.
            io.rec.publish_arena_word(f, stamp);
        }
        self.meta_filled_with(r, word, regs);
        if let Some(byte) = byte {
            self.memory_filled(io, r, byte);
            // The clear stamps an existing image after the fill, yet both hold the fill's bytes. Keep the ordered origin, as creation does.
            if let Some(stamp) = published {
                let recording = io.rec.recording();
                self.remember_filled_arena_mirrors(io.arena, r, byte, stamp, recording);
            }
        }
    }

    /// `memory_filled` cleared existing images over `r` with the receipted fill put at `fill_stamp`. Each image whose newest write is
    /// that clear (stamped after the fill, its cell's producer the clear's own `Transfer`) mirrors the fill, cell by cell. An image the
    /// clear refused, a cell another producer wrote, or a fill short of the cell keeps the two-homes refusal. Cost: one index walk
    /// over `r` per receipted byte fill, one lookup per cell met.
    fn remember_filled_arena_mirrors(&mut self, arena: &dyn Arena, r: GuestRange, byte: u8, fill_stamp: u64, recording: u64) {
        if !self.contents.ledger.track || D::SAVED_REPLAY { return; }
        let end = r.base.saturating_add(r.len);
        for base in self.over(r.base, end) {
            self.remember_arena_mirror(arena, base, byte, Some((fill_stamp, recording)));
        }
    }

    // Covers only the reader's intersection with this layer. A clipped
    // success never marks a layer synchronized or exports the rest of it.
    // Names the first failed predicate, in evaluation order; the queries are the same ones the boolean form made.
    fn fill_cover_why(&self, arena: &dyn Arena, lo: u64, hi: u64, image: u64) -> Result<(), &'static str> {
        self.visit_fill_cover(arena, lo, hi, image, |_| Ok(()))
    }

    fn visit_fill_cover(&self, arena: &dyn Arena, lo: u64, hi: u64, image: u64,
        mut visit: impl FnMut(u32) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if lo >= hi { return Err("empty"); }
        if self.guest_reads.homes.lock().fills.is_empty() { return Err("no_fills"); }
        let mut next = lo;
        for (a, b, home, stamp) in self.contents.ledger.homes.pieces(lo, hi) {
            if a != next { return Err("gap"); }
            if home != ledger::homes::Home::Arena { return Err("not_arena"); }
            if stamp <= image { return Err("older_than_image"); }
            let Some(f) = self.guest_reads.homes.lock().fills.get(&stamp).copied() else { return Err("no_receipt") };
            let part = GuestRange { base: a, len: b - a };
            if f.point.start.before <= image { return Err("fill_before_image"); }
            if a < f.range.base || !f.range.base.checked_add(f.range.len).is_some_and(|z| b <= z) { return Err("outside_fill"); }
            if !matches!(self.refills.meta.find(a, b), metaclear::Found::Whole(m) if m.word == f.word) { return Err("meta_word"); }
            // PRT memory: only a zero word is the same bytes mapped or unmapped (`alias::prt_fill`). The order below pins the map generation.
            alias::prt_fill::fill_backing(arena, f, part)?;
            if !arena.ordered_fill(f, part) { return Err("unordered"); }
            visit(f.word)?;
            next = b;
        }
        if next == hi { Ok(()) } else { Err("short") }
    }

    /// A complete R32_UINT cell can be initialized by one native clear.
    /// Check every overlapping image's current layer, including dropped rows.
    pub(super) fn refill_clear_word(&self, arena: &dyn Arena, bytes: GuestRange) -> Option<u32> {
        let end = bytes.base.checked_add(bytes.len)?;
        if bytes.len == 0 || bytes.base % 4 != 0 || bytes.len % 4 != 0
            || self.contents.ledger.homes.unplaced != 0 || self.refills.voided.overlaps(bytes.base, end)
            || arena.unordered_sparse_map(bytes, false) || !self.alias_transfer_aux_clear(bytes)
        {
            return None;
        }
        let ledger = &self.contents.ledger;
        let mut newest = 0;
        for base in self.over(bytes.base, end) {
            let entry = self.active.surfaces.get(&base)?;
            let Some((lo, stride, layers)) = geometry(entry) else { return None };
            let stop = lo.checked_add(stride.checked_mul(u64::from(layers))?)?;
            let first = bytes.base.max(lo);
            let last = end.min(stop);
            if first >= last { continue; }
            for layer in ((first - lo) / stride)..=((last - 1 - lo) / stride) {
                let layer = u32::try_from(layer).ok()?;
                if (0..entry.levels).any(|mip| ledger.pending_color_store((base, mip, layer))) {
                    return None;
                }
                newest = newest.max(self.layer_stamp(base, entry, layer));
            }
        }
        let mut word = None;
        self.visit_fill_cover(arena, bytes.base, end, newest, |piece| {
            if word.is_some_and(|value| value != piece) { return Err("fill_not_uniform"); }
            word = Some(piece);
            Ok(())
        }).ok()?;
        word
    }

    #[cold]
    fn trace_fill_cover(&self, base: u64, layer: u32, clip: (u64, u64), image: u64, why: &'static str, mirror: Option<&'static str>) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static REPORTS: AtomicUsize = AtomicUsize::new(0);
        if REPORTS.fetch_add(1, Relaxed) >= 24 { return; }
        let ledger = &self.contents.ledger;
        let key = (base, 0, layer);
        let bound = self.active.surfaces.get(&base).and_then(|e| e.bound_writer);
        let (homes, more) = ledger.homes.trace_sample(clip.0, clip.1);
        let cache = self.guest_reads.homes.lock();
        let fills: Vec<_> = homes.iter().filter(|h| h.2 == ledger::homes::Home::Arena).map(|&(_, _, _, stamp)| {
            (stamp, cache.fills.get(&stamp).map(|f| (f.point.start.before, f.point.start.map, f.point.slot, f.point.batch, f.point.version, f.range.base, f.range.len, f.word)))
        }).collect();
        let (held, reset) = (cache.fills.len(), cache.reset);
        drop(cache);
        let reader = super::super::live::dcc_probe_reader();
        crate::info!("NFRAME LIVE fill_cover owner={base:#x} layer={layer} clip={clip:x?} image={image:#x} why={why} mirror={mirror:?} reader={reader:x?} bound={bound:?} refused={} full={} homes={homes:x?} more_homes={more} fills={fills:x?} held={held} reset={reset:#x}", ledger.refused.contains(&key), ledger.cover_full(&key));
    }

    /// Creation cleared this image from an exact recorded byte fill. The
    /// clear advances the image's bookkeeping stamp but cannot supersede the
    /// bytes the fill left in Arena. Capture the actual origin, including its
    /// ordering, while the new incarnation and the fill are both current.
    pub(super) fn remember_created_arena_mirror(&mut self, arena: &dyn Arena, base: u64, byte: u8) {
        self.remember_arena_mirror(arena, base, byte, None);
    }

    /// `derived`: (the fill's stamp, the recording of its clear) for an existing image `publish_fill` cleared; None for a creation clear.
    fn remember_arena_mirror(&mut self, arena: &dyn Arena, base: u64, byte: u8, derived: Option<(u64, u64)>) {
        let why = self.remember_arena_mirror_why(arena, base, byte, derived);
        if derived.is_some() && let Err(why) = why && why != "shape" && why != "no_surface" {
            self.trace_mirror_refused(base, why);
        }
    }

    /// `remember_arena_mirror`, naming the first reason no origin was kept for an existing image a receipted fill cleared (Ok: every origin
    /// tried was kept; a layered image tries each whole cell and names the first refusal even where another cell kept its origin).
    /// "shape" and "no_surface" are not images
    /// the clear could mirror (another aspect, level count, sample count or a surface this store does not hold).
    fn remember_arena_mirror_why(&mut self, arena: &dyn Arena, base: u64, byte: u8, derived: Option<(u64, u64)>) -> Result<(), &'static str> {
        if !self.contents.ledger.track || D::SAVED_REPLAY { return Err("not_tracking"); }
        if self.guest_reads.homes.get_mut().fills.is_empty() { return Err("no_fills"); }
        let Some(e) = self.active.surfaces.get(&base) else { return Err("no_surface") };
        if e.image == vk::Image::null() || e.levels != 1 || e.samples != 1 || e.aspect != vk::ImageAspectFlags::COLOR || e.volume {
            return Err("shape");
        }
        if e.compressed() { return Err("compressed"); }
        if e.layout.is_err() { return Err("layout"); }
        let Some((start, len)) = e.range else { return Err("no_range") };
        let Some(end) = start.checked_add(len) else { return Err("range_end") };
        if start != base || start >= end { return Err("range_base"); }
        // A sparse or dense owner is no one plain run of the memory: each whole cell must be proven bound and mapped now (`mapped_cell_epoch`),
        // judged before the homes are borrowed. A layer with no cell, an unmapped or partly resident one, a device-valued one or a pending map
        // names its refusal, and every cell the entry would stand for must pass.
        let mapped: Vec<Result<Option<u64>, &'static str>> = if e.sparse.is_none() && e.dense.is_none() { Vec::new() } else {
            if tsharp::is_unbound_base(base) { return Err("unbound_base"); }
            if e.layers == 0 || e.layers as usize > ledger::homes::CELL_LIMIT { return Err("layers"); }
            // Each cell is judged by itself: a layer an alias write reached (`AliasHoles`), an unmapped one or a partly resident one names its own
            // refusal and costs no other layer its origin. The whole-array entry below still needs every layer to pass.
            (0..e.layers).map(|y| match e.cell_span(0, y) {
                _ if e.alias_holes.has_layer(y) => Err("alias_holes"),
                Some((lo, hi)) if lo < hi => self.mapped_cell_epoch(arena, e, base, y, GuestRange { base: lo, len: hi - lo }, None)
                    .and_then(|g| g.ok_or("cell_unbound")).map(Some),
                _ => Err("cell_span"),
            }).collect()
        };
        let ledger = &self.contents.ledger;
        let homes = self.guest_reads.homes.get_mut();
        // A derived clear proves a cell only while that clear is the cell's one producer (every layer, for the whole-array entry).
        let produced = |y: u32| derived.is_none_or(|(_, recording)| matches!(ledger.last_color_store((base, 0, y)),
            Some(ledger::ColorStore::Transfer { recording: r }) if *r == recording));
        let mut remember = |layer: u32, lo: u64, hi: u64, image_stamp: u64, fill_stamp: u64| -> Result<(), &'static str> {
            let Some(fill) = homes.fills.get(&fill_stamp).copied() else { return Err("no_receipt") };
            if fill_stamp >= image_stamp { return Err("fill_not_older"); }
            if fill.word != u32::from_le_bytes([byte; 4]) { return Err("fill_word"); }
            if derived.is_some_and(|(stamp, _)| stamp != fill_stamp) { return Err("other_fill"); }
            if !(if layer == u32::MAX { (0..e.layers).all(|y| produced(y)) } else { produced(layer) }) { return Err("other_producer"); }
            if lo < fill.range.base || !fill.range.base.checked_add(fill.range.len).is_some_and(|end| hi <= end) { return Err("outside_fill"); }
            if !arena.ordered_fill(fill, GuestRange { base: lo, len: hi - lo }) { return Err("unordered"); }
            let proven = if mapped.is_empty() { None } else if layer == u32::MAX {
                mapped.iter().copied().collect::<Result<Vec<_>, _>>()?.first().copied().flatten()
            } else {
                mapped.get(layer as usize).copied().ok_or("cell_span")??
            };
            if homes.mirrors.len() == 4096 { homes.mirrors.pop_first(); }
            homes.mirrors.insert((base, layer), ArenaMirror { image: e.image, image_stamp, fill_stamp, transfer: derived.map(|d| d.1), mapped: proven });
            Ok(())
        };
        let stamp = |layer| ledger.latest_layer.get(&(base, layer)).copied().unwrap_or(0);
        // The usual single dispatch is still one lookup and one origin, regardless of layer count.
        let whole = ledger.homes.single_arena_stamp(start, end).map(|fill_stamp| remember(u32::MAX, start, end, stamp(0), fill_stamp));
        if matches!(whole, Some(Ok(()))) { return Ok(()); }
        // Creation can coalesce identical byte values from several dispatches. The stamps
        // and queue dependencies remain distinct. Keep only individually proven whole cells.
        // The same holds when the whole array was refused for one layer (an unmapped or alias-reached cell of a sparse or dense owner, another
        // producer): each layer that proves its own cell keeps its own origin, and the whole-array entry stays refused, so a reader of the
        // array as a whole still sees the refusal. The refusal named is the whole array's.
        if e.layers < 2 || e.layers as usize > ledger::homes::CELL_LIMIT { return whole.unwrap_or(Err("no_single_fill")); }
        let mut first = whole.unwrap_or(Ok(()));
        for layer in 0..e.layers {
            let Some((lo, hi)) = e.cell_span(0, layer) else { continue };
            if lo < start || hi > end || lo >= hi { continue; }
            let Some(fill_stamp) = ledger.homes.single_arena_stamp(lo, hi) else { continue };
            first = first.and(remember(layer, lo, hi, stamp(layer), fill_stamp));
        }
        first
    }

    /// The live note of an existing image a receipted fill cleared yet no origin was kept for, at most 24 owners, once each: the first
    /// predicate that failed (`remember_arena_mirror_why`). A decision only: the image keeps whatever verdict it had.
    #[cold]
    fn trace_mirror_refused(&self, base: u64, why: &'static str) {
        static SEEN: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        if !self.contents.ledger.home_trace_active() { return; }
        let Ok(mut seen) = SEEN.lock() else { return };
        if seen.len() >= 24 || seen.contains(&base) { return; }
        seen.push(base);
        let ledger = &self.contents.ledger;
        let e = self.active.surfaces.get(&base);
        crate::info!("NFRAME LIVE mirror_refused owner={base:#x} why={why} image_stamp={:#x} homes={:x?} frame={}",
            ledger.latest_layer.get(&(base, 0)).copied().unwrap_or(0),
            e.and_then(|e| e.range).map(|(a, n)| ledger.homes.trace_sample(a, a.saturating_add(n))),
            self.contents.frame_no);
    }

    /// Whether the clear that is `base`'s newest write of `layer` (`image_stamp`) is the clear of a receipted fill that still holds the layer's
    /// bytes in the arena: the first predicate that fails, in evaluation order, else Ok. The proof is the clear's own, taken when
    /// `remember_arena_mirror` ran: the same fill bytes, the clear the cell's one producer, the fill ordered. It stands only while nothing
    /// wrote the range since (the image's stamp, the homes, the producer and the metadata word are all re-read here). `(lo, hi)` is the part
    /// of the layer `(start, end)` the reader needs; the whole layer when called for the layer's verdict.
    fn arena_mirror_why(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32,
        (start, end): (u64, u64), (lo, hi): (u64, u64), image_stamp: u64,
    ) -> Result<(), &'static str> {
        let (mirror, fill) = {
            let homes = self.guest_reads.homes.lock();
            let Some(mirror) = [layer, u32::MAX].into_iter()
                .filter_map(|i| homes.mirrors.get(&(base, i)))
                .find(|m| m.image_stamp == image_stamp && m.image == e.image).copied()
            else { return Err("no_mirror") };
            let Some(fill) = homes.fills.get(&mirror.fill_stamp).copied() else { return Err("no_receipt") };
            (mirror, fill)
        };
        let ledger = &self.contents.ledger;
        let key = (base, 0, layer);
        if e.image != mirror.image || image_stamp != mirror.image_stamp { return Err("image"); }
        if ledger.homes.unplaced != 0 { return Err("unplaced"); }
        if e.stale || e.incomplete { return Err("stale_or_incomplete"); }
        if e.prior_shape_wrote || e.created_holes { return Err("prior_shape_or_holes"); }
        if !e.pending.is_empty() || !e.deferred.is_empty() { return Err("pending"); }
        if e.cell_span(0, layer) != Some((start, end)) { return Err("cell_span"); }
        // A sparse or dense owner's proof stands only while the same map generation still binds and maps the whole cell, with no map pending
        // and no alias write marked over the image; the owner's kind and the mirror's must agree. Judged again here, not trusted from the proof.
        if (e.sparse.is_some() || e.dense.is_some()) != mirror.mapped.is_some() { return Err("mapping_changed"); }
        if mirror.mapped.is_some() {
            if tsharp::is_unbound_base(base) { return Err("unbound_base"); }
            // Layer-local: an alias write that reached another layer of the owner leaves this cell's proof to its own checks.
            if e.alias_holes.has_layer(layer) { return Err("alias_holes"); }
            self.mapped_cell_epoch(arena, e, base, layer, GuestRange { base: start, len: end.saturating_sub(start) }, mirror.mapped)?;
        }
        if !ledger.recorded.contains(&key) { return Err("not_recorded"); }
        if !ledger.cover_full(&key) { return Err("cover_partial"); }
        if ledger.refused.contains(&key) { return Err("refused_cell"); }
        if ledger.dropped.contains(&key) { return Err("dropped_cell"); }
        if !match ledger.last_color_store(key) {
            None => true,
            Some(ledger::ColorStore::Transfer { recording }) => mirror.transfer == Some(*recording),
            Some(_) => false,
        } {
            return Err("other_producer");
        }
        if ledger.pending_color_store(key) { return Err("pending_producer"); }
        if self.refills.voided.overlaps(lo, hi) { return Err("voided"); }
        if ledger.homes.single_arena_stamp(lo, hi) != Some(mirror.fill_stamp) { return Err("newer_or_other_home"); }
        let part = GuestRange { base: lo, len: hi - lo };
        if !matches!(self.refills.meta.find(lo, hi), metaclear::Found::Whole(m) if m.word == fill.word) { return Err("meta_word"); }
        if arena.save_hole(part).is_some() || arena.non_resident(part) || arena.prt_region(part) { return Err("backing"); }
        if !arena.ordered_fill(fill, part) { return Err("unordered"); }
        Ok(())
    }

    /// What bars the cover and mirror proofs for this owner before any is tried: the owner's own kinds of memory (a sparse, dense or device-valued
    /// image is not one plain run of the memory), or the unbound stand-in.
    fn cover_barred(&self, base: u64, e: &Entry) -> Option<&'static str> {
        if e.sparse.is_some() { Some("sparse") }
        else if e.dense.is_some() { Some("dense") }
        else if !e.device_value.is_empty() { Some("device_value") }
        else if tsharp::is_unbound_base(base) { Some("unbound_base") }
        else { None }
    }

    /// `cover_barred` for the one layer a verdict or read consumes. A sparse, dense or unbound owner stays barred whole (its memory is no one plain
    /// run, whichever layer is read). `Entry::device_value` names exact layer runs: only a layer inside a run holds the device's value for a
    /// non-resident region, so the bar applies to that layer alone and every other layer of the image is judged by the proof's own per-piece checks
    /// (receipt, order, metadata word, `non_resident`, `prt_region`, `save_hole`). Cost: one comparison of a short run list.
    fn cover_barred_layer(&self, base: u64, e: &Entry, layer: u32) -> Option<&'static str> {
        match self.cover_barred(base, e) {
            // `cover_barred` tests sparse and dense before the device runs, so this answer means the runs barred it; the unbound stand-in,
            // tested after them, still bars the layer.
            Some("device_value") if !alias::in_device_runs(&e.device_value, layer) => tsharp::is_unbound_base(base).then_some("unbound_base"),
            barred => barred,
        }
    }

    /// `cover_barred_layer` for a reader that has the arena: a sparse or dense owner is no longer barred for a layer whose whole cell is bound and
    /// mapped now (`mapped_cell_epoch`), so the receipt, order, metadata and backing proofs are tried on it. Any other bar, an unmapped,
    /// partly resident, device-valued or missing layer, no map generation (a replay arena) and a pending map keep the original name.
    /// Residency admits nothing by itself. Cost: `cover_barred_layer`'s, plus one cell's mapping lookups for a sparse or dense owner.
    fn cover_barred_live(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32) -> Option<&'static str> {
        match self.cover_barred_layer(base, e, layer) {
            Some(why @ ("sparse" | "dense")) => {
                if tsharp::is_unbound_base(base) || e.alias_holes.has_layer(layer) { return Some(why); }
                let range = e.cell_span(0, layer).filter(|&(lo, hi)| lo < hi).map(|(lo, hi)| GuestRange { base: lo, len: hi - lo });
                match range.map(|r| self.mapped_cell_epoch(arena, e, base, layer, r, None)) {
                    Some(Ok(Some(_))) => None,
                    _ => Some(why),
                }
            }
            barred => barred,
        }
    }

    /// The live note of a first overlap a fill proof was never tried on (`cover_barred`), at most 16 owners, once each. A decision only.
    #[cold]
    fn trace_cover_bypass(&self, base: u64, layer: u32, stamp: u64, why: &'static str) {
        static SEEN: std::sync::Mutex<Vec<(u64, u32)>> = std::sync::Mutex::new(Vec::new());
        if !self.contents.ledger.home_trace_active() { return; }
        let Ok(mut seen) = SEEN.lock() else { return };
        if seen.len() >= 16 || seen.contains(&(base, layer)) { return; }
        seen.push((base, layer));
        crate::info!("NFRAME LIVE fill_cover_bypass owner={base:#x} layer={layer} why={why} stamp={stamp:#x} frame={}", self.contents.frame_no);
    }

    fn read_verdict(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32, start: u64, size: u64, r: GuestRange) -> Verdict {
        let v = self.layer_verdict(arena, base, e, layer);
        // A compressed owner is the engine's plain image (`layer_verdict_with`), and the whole-layer receipted cover there already
        // accepts it. The reader's clip is a subset of that proof with the same per-piece checks (receipt, order, metadata word, backing),
        // so the compression flag is no reason to skip it: the receipted bytes are the valid subset, the rest of the layer stays unexported.
        if v == Verdict::Refuse(name::IMAGE_TWO_HOMES) && self.contents.ledger.track && !D::SAVED_REPLAY {
            if let Some(why) = self.cover_barred_live(arena, base, e, layer) {
                self.trace_cover_bypass(base, layer, self.layer_stamp(base, e, layer), why);
            } else if let (Some(end), Some(stop)) = (start.checked_add(size), r.base.checked_add(r.len)) {
                let (lo, hi) = (start.max(r.base), end.min(stop));
                let stamp = self.layer_stamp(base, e, layer);
                if lo < hi {
                    let fill = self.fill_cover_why(arena, lo, hi, stamp);
                    if fill.is_ok() { return Verdict::Arena; }
                    let mirror = self.arena_mirror_why(arena, base, e, layer, (start, end), (lo, hi), stamp);
                    if mirror.is_ok() { return Verdict::Arena; }
                    if let Err(why) = fill && self.contents.ledger.home_trace_active() {
                        self.trace_fill_cover(base, layer, (lo, hi), stamp, why, mirror.err());
                    }
                }
            }
        }
        v
    }

    /// The stamp of the latest recorded write of layer `layer` of the surface at `base` (0: none this frame; a volume is one layer).
    fn layer_stamp(&self, base: u64, e: &Entry, layer: u32) -> u64 {
        if e.volume {
            self.contents.ledger.latest.get(&base).copied().unwrap_or(0)
        } else {
            self.contents.ledger.latest_layer.get(&(base, layer)).copied().unwrap_or(0)
        }
    }

    /// The live note of a layer the arena holds by a whole-cell debt (`arena_holds_layer`), at most 16 lines: the image is not written back
    /// there. A decision only: no command is recorded by it, and the refill's own copy says nothing of GPU completion.
    #[cold]
    fn trace_arena_held_layer(&self, base: u64, e: &Entry, layer: u32) {
        use ash::vk::Handle as _;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        if !self.retirement.live_retire || SEEN.load(Relaxed) >= 16 || SEEN.fetch_add(1, Relaxed) >= 16 {
            return;
        }
        crate::info!("NFRAME LIVE arena_held_layer cmd={} base={base:#x} image={:#x} layer={layer} stamp={:#x} frame={}",
            crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd), e.image.as_raw(), self.layer_stamp(base, e, layer), self.contents.frame_no);
    }

    /// The parts of `lr` (a layer of the surface at `base`, last written at `stamp`) that recorded buffer writes newer than that write hold,
    /// ordered by the homes table where the arena keeps no write stamps (the live arena: `gpu_written_none_newer` is false and
    /// `gpu_written_newer_pieces` None). The table puts every recorded buffer, CP, DMA and fill write at the next stamp of the clock the
    /// image's own writes use (`homes_memory_written`), so the image's bytes are the layer's newest wherever no Arena home is newer than its
    /// write. Sorted and merged, as `Arena::gpu_written_newer_pieces`. None, and the refusal stands: not a tracking live store; no write stamp
    /// of this frame for the layer (its order against earlier writes is unknown); a write the table could not place (`unplaced`); a write of
    /// unknown extent since the layer's (`Homes::reset`) or one the arena holds pending without a known reach; or a newer home that is not
    /// the arena's (another surface's bytes or a writer that did not run: neither is this image's to write back or to cut around).
    /// A CPU store the table never saw is not in this order: the engine has no write mark dated by this clock. Cost: one table walk over the layer.
    fn homes_newer_pieces(&self, arena: &dyn Arena, base: u64, lr: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
        let ledger = &self.contents.ledger;
        if !self.retirement.live_retire || !ledger.track || D::SAVED_REPLAY || stamp == 0 || ledger.homes.unplaced != 0 {
            return None;
        }
        let end = lr.base.checked_add(lr.len).filter(|&e| e > lr.base)?;
        // The arena's pending pieces carry no stamp, so they are used here only as the known-reach guard: None is a pending write of unknown
        // extent (`LiveArena`: a wide write), and the order is then unprovable. The reach is not needed to place a known piece: the table
        // already holds every recorded write of the frame at its own stamp, so a pending write newer than the layer's is a newer piece in
        // the walk below (an Arena one is cut around, any other home refuses), and a pending write the walk shows older than the layer's
        // write, or that no piece of this frame's table names (an earlier frame's), is recorded before the write-back this sync records.
        // An unplaced write and a write of unknown extent since the layer's (`reset`) are the only ways the table can lack a newer write,
        // and both refuse here.
        arena.gpu_pending_write_pieces(lr)?;
        if self.guest_reads.homes.lock().reset >= stamp {
            return None;
        }
        let mut parts: Vec<(u64, u64)> = Vec::new();
        for (a, b, home, at) in ledger.homes.pieces(lr.base, end) {
            if at <= stamp {
                continue;
            }
            match home {
                ledger::homes::Home::Arena => match parts.last_mut() {
                    Some(p) if p.1 == a => p.1 = b,
                    _ => parts.push((a, b)),
                },
                ledger::homes::Home::Cell { base: w, .. } | ledger::homes::Home::Surface { base: w } if w == base => {}
                _ => return None,
            }
        }
        Some(parts)
    }

    /// The live note of a layer whose newer buffer writes the homes table ordered (`homes_newer_pieces`), at most 16 lines. A decision only:
    /// the write-back it allows is recorded, and completed, by the sync that runs it.
    #[cold]
    fn trace_homes_ordered_layer(&self, base: u64, e: &Entry, layer: u32, parts: &[(u64, u64)]) {
        use ash::vk::Handle as _;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        if !self.retirement.live_retire || SEEN.load(Relaxed) >= 16 || SEEN.fetch_add(1, Relaxed) >= 16 {
            return;
        }
        crate::info!("NFRAME LIVE homes_ordered_layer cmd={} base={base:#x} image={:#x} layer={layer} stamp={:#x} newer_parts={parts:x?} frame={}",
            crate::gpu::native_frame::compute::cmd_name(self.contents.ledger.cmd), e.image.as_raw(), self.layer_stamp(base, e, layer), self.contents.frame_no);
    }

    /// Where the newest bytes of layer `layer` of the surface at `base` are, and whether the image's can be given. See the module doc.
    fn layer_verdict(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32) -> Verdict {
        let v = self.layer_verdict_of(arena, base, e, layer);
        if self.census_on() {
            Counts::bump(&self.recorders.counts.verdicts, match v {
                Verdict::Arena | Verdict::AsIs(_) => 0,
                Verdict::Image => 1,
                Verdict::Refuse(_) => 2,
            });
        }
        v
    }

    fn layer_verdict_of(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32) -> Verdict {
        self.layer_verdict_with(arena, base, e, layer, msaaimg::available)
    }

    /// Creation can materialize a proven buffer fill by clearing a new image.
    /// This gives the image a stamp, but the fill still owns all guest bytes,
    /// including padding. Never export a newer-looking copy over that memory.
    /// A placed write cuts the fill, an unknown write clears the fills, and a
    /// real image store cuts its home. Require the original proof on every layer.
    fn intact_arena_clear(&self, arena: &dyn Arena, base: u64, e: &Entry, stamp: u64) -> Result<(), &'static str> {
        let ledger = &self.contents.ledger;
        if e.levels != 1 || e.layers == 0 || e.layers as usize > ledger::homes::CELL_LIMIT || e.samples != 1
            || e.aspect != vk::ImageAspectFlags::COLOR || e.volume || e.compressed() || e.sparse.is_some()
            || e.dense.is_some() || !e.device_value.is_empty() || e.saved_gpu || e.native_made || e.prior_shape_wrote
            || e.bound_writer.is_some() || e.stale || e.incomplete || e.created_holes || !e.alias_holes.is_empty()
            || !e.pending.is_empty() || !e.deferred.is_empty() || e.filled != (0, 0) || self.alias_record(base).is_some()
            || tsharp::is_unbound_base(base)
        {
            return Err("surface");
        }
        let layout = e.layout.as_ref().map_err(|_| "layout")?;
        let stride = layout.slice_size;
        let len = stride.checked_mul(u64::from(e.layers)).ok_or("length")?;
        let end = base.checked_add(len).ok_or("end")?;
        if stride == 0 || e.range != Some((base, len)) || e.slice != Some(stride) || layout.mips.len() != 1
            || layout.msaa.is_some() || layout.thick.is_some() || layout.repack
            || guest_plane(e) != Some((vk::ImageAspectFlags::COLOR, 1u32.checked_shl(layout.elem_log2).ok_or("element")?))
        {
            return Err("layout");
        }
        let byte = self.fill_over(base, end).ok_or("no_whole_fill")?;
        fill_clear_value(e.format, byte).map_err(|_| "inexact")?;
        if !ledger.homes.intact_arena_before(base, end, stamp) { return Err("home"); }
        for y in 0..e.layers {
            let key = (base, 0, y);
            let lo = base + stride * u64::from(y);
            if e.cell_span(0, y) != Some((lo, lo + stride)) || ledger.latest_layer.get(&(base, y)) != Some(&stamp)
                || !ledger.recorded.contains(&key) || !ledger.cover_full(&key) || ledger.refused.contains(&key)
                || ledger.dropped.contains(&key) || ledger.last_color_store(key).is_some()
            {
                return Err("cell");
            }
        }
        if self.unproven_view(base, base, 0, 0, (0, e.layers)).is_some() { return Err("contents"); }
        let all = GuestRange { base, len };
        if arena.save_hole(all).is_some() || arena.non_resident(all) || arena.prt_region(all) || !arena.device_wrote(all) {
            return Err("backing");
        }
        match arena.gpu_pending_write_pieces(all) {
            Some(writes) if writes.is_empty() => Ok(()),
            Some(_) => Err("pending"),
            None => Err("unknown"),
        }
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
        // Every cell of the layer is owed the arena's bytes whole by a debt made where the arena held their newest bytes, and the image was
        // not written since (`arena_holds_layer`: an image made from them, or a parked image restored after its read wrote the held image's
        // range and its own tail to the arena, `owe_held_tail`). The image's copy is older at every byte: written back, it would put older
        // words over the held image's and the tail's newest ones, so the arena's are the layer's (the refill then reads them, ordered after
        // both write-backs by their recorded buffer writes). The live stamp-less arena would otherwise refuse it as `image_two_homes`.
        if self.arena_holds_layer(base, e, layer) {
            self.trace_arena_held_layer(base, e, layer);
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
            // The homes table's order stands in for the arena's missing stamps (`homes_newer_pieces`): the layer is then the image's outside the
            // arena's newer parts, as for a stamped arena, and the checks below decide it. Else the refusal stands.
            let mut ordered = false;
            if self.contents.ledger.track && !D::SAVED_REPLAY {
                // The live arena keeps no write stamps (`QueueArena`: the queries above say nothing). The homes table orders the recorded
                // writes by the same clock, and a dispatch fill's receipt proves its bytes and their order for this reader (`fill_cover_why`,
                // `Arena::ordered_fill`). Receipted fills newer than the layer's write over every byte of it: the arena holds the layer's
                // newest bytes, as a buffer write over the whole layer does in the replay (`gpu_written_newer` above), whatever the layer's
                // own writer was (one that never ran included). A home with no receipt, a skipped writer, an unordered fill, or any write of
                // unknown extent since (it forgets every receipt) keeps the refusal. Cost: one walk of the layer's homes.
                let cover = self.fill_cover_why(arena, lr.base, lr.base.saturating_add(lr.len), stamp);
                if cover.is_ok() {
                    return Verdict::Arena;
                }
                if stamp != 0 {
                    let proof = self.intact_arena_clear(arena, base, e, stamp);
                    // The clear of a receipted fill is stamped after that fill (`publish_fill`), yet the bytes are the fill's and the fill is
                    // the arena's: the mirror kept when the clear ran (`remember_arena_mirror`) proves them equal, and is re-read against every
                    // later write (`arena_mirror_why`), so a later image write, producer or home over the layer is the older proof refused.
                    // Whole layer only here: a reader's clip is `read_verdict`'s. Tried before the homes table, which would else make the
                    // clear the layer's newest bytes and owe a write-back of an image holding only what the arena already holds.
                    let mirror = if proof.is_ok() { Ok(()) } else if let Some(why) = self.cover_barred_live(arena, base, e, layer) { Err(why) } else {
                        match lr.base.checked_add(lr.len) {
                            Some(end) => self.arena_mirror_why(arena, base, e, layer, (lr.base, end), (lr.base, end), stamp),
                            None => Err("end"),
                        }
                    };
                    if self.contents.ledger.home_trace_active() {
                        use std::sync::atomic::{AtomicUsize, Ordering};
                        static REPORTS: AtomicUsize = AtomicUsize::new(0);
                        if REPORTS.fetch_add(1, Ordering::Relaxed) < 24 {
                            crate::info!("NFRAME LIVE home_clear owner={base:#x} layer={layer} stamp={stamp:#x} proof={proof:?} cover={cover:?} mirror={mirror:?}");
                        }
                    }
                    if proof.is_ok() || mirror.is_ok() { return Verdict::Arena; }
                }
                if let Some(parts) = self.homes_newer_pieces(arena, base, lr, stamp) {
                    self.trace_homes_ordered_layer(base, e, layer, &parts);
                    // Recorded buffer writes newer than the image's own cover every byte of the layer: the arena's bytes are the layer's.
                    if parts == [(lr.base, lr.base.saturating_add(lr.len))] {
                        return Verdict::Arena;
                    }
                    ordered = true;
                }
            }
            if !ordered {
                // G487 carry (N2c): two homes with no provable order give the memory as the game holds it, counted; strict refuses.
                return self.unserved(name::IMAGE_TWO_HOMES, "two_homes");
            }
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
        let Some((aspect, plane_bytes)) = guest_plane(e) else {
            self.trace_depth_failure("guest_plane", false, || format!("owner={base:#x} layer={layer} range={lr:x?} format={:?} samples={} conversion={:?}", e.format, e.samples, e.depth_layout.map(|d| d.conv)));
            return self.unserved(name::IMAGE_GUEST_DEPTH_UNSERVED, GUEST_DEPTH_UNSERVED_AS_IS);
        };
        if aspect == vk::ImageAspectFlags::DEPTH {
            if let Err(why) = e.checked_plane(DsPlane::Depth, e.image, (0, e.levels), (layer, 1)) {
                return self.unserved(why, GUEST_DEPTH_UNSERVED_AS_IS);
            }
        }
        let Ok(layout) = &e.layout else { return self.layout_unnamed(name::IMAGE_GUEST_LAYOUT_UNKNOWN) };
        if u64::from(plane_bytes) != 1u64 << layout.elem_log2 {
            return self.layout_unnamed(name::IMAGE_GUEST_FORMAT);
        }
        // A volume with a mip tail: strict refuses. Under carry the non-tail levels are the image's (the kernel's volume words) and the tail levels the memory's
        // as it is (`carry_level_skip`, `GUEST_VOLUME_TAIL_AS_IS`): the kernel has no tail coordinates for a volume (`NativeLayout::device_words`).
        if layout.thick.is_some() && layout.mips.iter().any(|m| m.tail.is_some()) && !self.carrying() {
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
                return self.unserved(why, GUEST_MSAA_ROUTE_AS_IS);
            }
        }
        // A level nothing ever wrote into the image is not the image's (`heldlevels.rs`): its bytes are the memory's, the arena holds them, and
        // the sync below does not copy it. It is no reason to refuse the layer; a layer none of whose levels the image holds is the arena's.
        let never = self.never_held_mask(base, e, heldlevels::Reader::Buffer);
        let levels = e.levels.saturating_sub(1);
        if never != 0 && (0..=levels).all(|l| heldlevels::in_mask(never, l)) {
            return Verdict::Arena;
        }
        // G487 carry: the levels the image holds and proves are the image's, every other level is the memory's as it is (`carry_level_skip`).
        if self.carrying() {
            return self.carry_levels_verdict(base, e, layout, layer, never);
        }
        // Contents the image holds must be proven (a command that ran wrote them, or the save does), as for any read of them.
        let runs = if never == 0 { vec![(0, levels)] } else { heldlevels::runs_without(0, levels, |l| heldlevels::in_mask(never, l)) };
        for (first, last) in runs {
            if let Some((n, level, _)) = self.unproven_view(base, base, first, last, (layer, 1)) {
                let unfilled = !(e.filled.0..=e.filled.1).contains(&level)
                    && !e.holes_for_plane(DsPlane::Depth, (layer, 1)).at(level, layer);
                return Verdict::Refuse(if n == hole::IMAGE_CONTENTS_UNPROVEN && unfilled { name::TEXTURE_VIEW_UNFILLED } else { n });
            }
        }
        // A level no upload and no command filled holds nothing of the memory's: it is not synced, and so the memory is not the image's.
        let mips = layout.mips.len();
        if mips > e.levels as usize || (0..mips as u32).any(|l| !heldlevels::in_mask(never, l) && !(l >= e.filled.0 && l <= e.filled.1 || self.contents.ledger.level_recorded(base, l, (layer, 1)))) {
            return Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED);
        }
        Verdict::Image
    }

    /// The first layer of the surface at `base` that overlaps `r` and is not the arena's, with its verdict.
    fn first_owed(&self, arena: &dyn Arena, base: u64, r: GuestRange, writers: Option<RefillWriters<'_>>) -> Option<(u32, Verdict)> {
        let e = self.active.surfaces.get(&base)?;
        let (lo, ss, layers) = geometry(e)?;
        let end = r.base.saturating_add(r.len);
        let first = (r.base.max(lo) - lo) / ss;
        let last = ((end.min(lo + ss * u64::from(layers)).saturating_sub(1)).saturating_sub(lo) / ss).min(u64::from(layers) - 1);
        (first..=last).map(|l| l as u32).find_map(|l| {
            let start = lo + u64::from(l) * ss;
            if writers.is_some_and(|w| !w.includes(base, start, start + ss)) {
                return None;
            }
            match self.read_verdict(arena, base, e, l, start, ss, r) {
                Verdict::Arena => None,
                v => Some((l, v)),
            }
        })
    }

    /// The first GPU-image base of the save inside `r` that no surface of the store covers, with the refusal that names it: the arena's
    /// bytes there are not the memory's, and there is no layout to give an image's bytes by.
    fn uncovered_hole(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        let end = r.base.saturating_add(r.len);
        let mut from = r.base;
        let own = self.own_stencil_of(r);
        while let Some(b) = arena.gpu_image_from(from) {
            if b >= end {
                return None;
            }
            if let Some(s) = own.filter(|s| b >= s.base && b < s.base.saturating_add(s.len)) {
                from = s.base.saturating_add(s.len);
                continue;
            }
            // The stencil plane of a depth image the store holds is memory of that image: its layers' newest bytes are `auxiliary_meeting`'s to give or refuse.
            if let Some(plane_end) = self.held_stencil_plane_end(b) {
                from = plane_end;
                continue;
            }
            if self.over(b, b + 1).is_empty() {
                return Some(self.uncovered_name(arena, b));
            }
            from = b.checked_add(1)?;
        }
        None
    }

    /// The end of the stencil plane of a surface the store holds that contains `b` (None: no held surface has a stencil plane there). One pass over the plane index.
    fn held_stencil_plane_end(&self, b: u64) -> Option<u64> {
        self.index().aux.iter().find(|&&(a, z, meta, _)| !meta && a <= b && b < z).map(|&(_, z, _, _)| z)
    }

    /// The refusal for the GPU-image memory at `b` that no surface of the store covers. The base of a depth image's stencil plane (`stencil_of`)
    /// is not covered by the depth plane's range: the plane has its layout (R8 in `stencil_sw_mode`) but its newest bytes are not proven (see
    /// `guest_plane`), so it is named `image_guest_depth_unserved`, not a layout nobody knows.
    fn uncovered_name(&self, arena: &dyn Arena, b: u64) -> &'static str {
        match arena.save_hole_at(b) {
            Some("target_dcc" | "target_htile") => {
                self.note_guest_compressed("uncovered_name", b, None);
                name::IMAGE_GUEST_BYTES_COMPRESSED
            }
            _ if self.depth_bindings.stencil_of.contains_key(&b) => {
                self.trace_depth_failure("uncovered_stencil", false, || format!("owner={:x?} address={b:#x}", self.depth_bindings.stencil_of.get(&b)));
                name::IMAGE_GUEST_DEPTH_UNSERVED
            }
            _ => name::IMAGE_GUEST_LAYOUT_UNKNOWN,
        }
    }

    /// See [`ImageStore::guest_cut`].
    pub(super) fn guest_cut_of(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        let end = base.saturating_add(super::super::compute::UNBOUNDED_MAX);
        // The surfaces that reach above `base` inside the window a pointer can be bound to: the first of their layers above `base` whose
        // newest bytes are an image's is where the arena's bytes stop being the memory's.
        let window = GuestRange { base, len: end - base };
        let mut best = self.auxiliary_meeting(arena, window, None).map(|(at, _)| at);
        // The first stencil layer above `base` whose newest bytes are the aspect's (a reader's sync gives them): the arena's bytes stop being the memory's there.
        if let Some(at) = self.stencil_cut(arena, base, window) {
            best = Some(best.map_or(at, |b| b.min(at)));
        }
        for b in self.over(base.saturating_add(1), end) {
            let Some(e) = self.active.surfaces.get(&b) else { continue };
            let Some((elo, ss, layers)) = geometry(e) else { continue };
            for l in 0..layers {
                let at = elo + u64::from(l) * ss;
                if best.is_some_and(|c| at >= c) {
                    break;
                }
                if at > base && !matches!(self.layer_verdict(arena, b, e, l), Verdict::Arena | Verdict::AsIs(_)) {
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
            let served = b == base && self.over(b, b + 1).into_iter().any(|s| self.first_owed(arena, s, GuestRange { base: b, len: 1 }, None).is_some_and(|(_, v)| v == Verdict::Image));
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
        self.guest_sync_state_for(arena, r, None)
    }

    #[inline]
    fn guest_sync_state_for(&self, arena: &dyn Arena, r: GuestRange, refill: Option<RefillSync>) -> (bool, bool) {
        if r.len == 0 {
            return (false, false);
        }
        let end = r.base.saturating_add(r.len);
        let over = self.over(r.base, end);
        let met = !over.is_empty();
        let writers = self.refill_writers(refill);
        let owed = over.iter().any(|&b| self.first_owed(arena, b, r, writers).is_some()) || self.auxiliary_meeting(arena, r, refill).is_some() || self.uncovered_hole(arena, r).is_some()
            || !self.stencil_sync_plan(arena, r).is_empty() || !self.key_spans(arena, r, &over).is_empty()
            || (refill.is_none() && !self.carried_stencil(arena, r).is_empty());
        (met, owed)
    }

    /// See [`ImageStore::guest_sync_owed`].
    pub(super) fn guest_sync_owed_of(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        self.guest_sync_owed_for(arena, r, None)
    }

    pub(super) fn guest_sync_owed_for(&self, arena: &dyn Arena, r: GuestRange, refill: Option<RefillSync>) -> bool {
        if r.len == 0 { return false; }
        let (met, owed) = self.guest_sync_state_for(arena, r, refill);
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

    fn refill_writers(&self, refill: Option<RefillSync>) -> Option<RefillWriters<'_>> {
        let RefillSync { target, alias_only: true } = refill? else { return None };
        let rec = self.alias_record(target).filter(|rec| !rec.alias.is_empty())?;
        Some(RefillWriters { target, spans: &rec.alias })
    }

    /// First layer refusal per command and destination, in the existing replay image dump.
    #[cold]
    fn log_refill_sync_stop(&self, refill: RefillSync, r: GuestRange, base: u64, layer: u32, reason: &'static str) {
        use std::fmt::Write;

        let ledger = &self.contents.ledger;
        let target = refill.target;
        let cmd = super::super::compute::cmd_name(ledger.cmd);
        let prefix = format!("{cmd}: refill sync rejected ");
        let mut checks = ledger.checks.borrow_mut();
        let rows = checks.entry(target).or_default();
        if rows.len() >= 64 || rows.iter().any(|line| line.starts_with(&prefix)) {
            return;
        }
        let end = r.base.saturating_add(r.len);
        let writers = self.refill_writers(Some(refill));
        let mut line = format!("{prefix}target={target:#x} range={:#x}..{end:#x} source={base:#x} layer={layer}: {reason}", r.base);
        if let Some(rec) = self.alias_record(target) {
            let spans = rec.alias.iter().filter(|&&(a, z, _)| a < end && r.base < z);
            let _ = write!(line, " alias spans (first 16):");
            for &(a, z, writer) in spans.take(16) {
                let _ = write!(line, " {a:#x}..{z:#x}->{writer:#x}");
            }
        }
        let homes = ledger.homes.pieces(r.base, end);
        let _ = write!(line, " homes={:x?}", &homes[..homes.len().min(16)]);
        // Always include the actual refusal source, even if the range has many overlapping candidates.
        for source in std::iter::once(base).chain(self.over(r.base, end).into_iter().filter(|&source| source != base)).take(8) {
            let Some(e) = self.active.surfaces.get(&source) else { continue };
            let Some((lo, stride, _)) = geometry(e) else { continue };
            let y = if source == base { layer } else { ((r.base.max(lo) - lo) / stride) as u32 };
            let start = lo + u64::from(y) * stride;
            let selected = writers.is_none_or(|w| w.includes(source, start, start + stride));
            let stamp = self.layer_stamp(source, e, y);
            let _ = write!(line, " candidate={source:#x} layer={y} selected={selected} stamp={stamp} saved={} native={}", e.saved_gpu, e.native_made);
            for mip in (0..e.levels).take(16) {
                let key = (source, mip, y);
                let proof = self.unproven_view(source, source, mip, mip, (y, 1));
                let recorded = ledger.recorded.contains(&key);
                let cover = ledger.cover_full(&key);
                let _ = write!(line, " L{mip}:{proof:?}(recorded={recorded},full={cover}");
                if let Some(writes) = ledger.writers.get(&key) {
                    let names: Vec<_> = writes.iter().take(8).map(|&cmd| super::super::compute::cmd_name(cmd)).collect();
                    let _ = write!(line, ",writers={names:?}");
                }
                line.push(')');
            }
        }
        rows.push(line);
    }

    /// The first failed arena placement of a refill. Dump logging only. Inspect layout
    /// coverage separately from ownership: image transfers cannot supply tile padding.
    #[cold]
    fn log_refill_writeback_range(
        &self, arena: &dyn Arena, refill: RefillSync, requested: GuestRange, source: u64, layer: u32,
        range: GuestRange, why: &'static str,
    ) {
        use std::fmt::Write;
        use super::super::file_host::BLOCK_BYTES;

        let ledger = &self.contents.ledger;
        let cmd = super::super::compute::cmd_name(ledger.cmd);
        let prefix = format!("{cmd}: refill write-back rejected ");
        let mut checks = ledger.checks.borrow_mut();
        let rows = checks.entry(refill.target).or_default();
        if rows.len() >= 64 || rows.iter().any(|line| line.starts_with(&prefix)) {
            return;
        }
        let end = range.base.saturating_add(range.len);
        let requested_end = requested.base.saturating_add(requested.len);
        let mut line = format!(
            "{prefix}target={:#x} requested={:#x}..{requested_end:#x} source={source:#x} layer={layer} locate={:#x}..{end:#x} reason={why} alias_only={}",
            refill.target, requested.base, range.base, refill.alias_only
        );
        let mut at = range.base;
        let (mut located, mut missing, mut first_missing) = (0, 0, None);
        // Image layers can be much larger than the replay's individual arena blocks.
        while at < end && located + missing < 1024 {
            let stop = ((at | (BLOCK_BYTES - 1)).saturating_add(1)).min(end);
            match arena.locate(GuestRange { base: at, len: stop - at }) {
                Ok(_) => located += 1,
                Err(reason) => {
                    missing += 1;
                    first_missing.get_or_insert((at, reason));
                }
            }
            at = stop;
        }
        let _ = write!(line, " blocks_located={located} blocks_missing={missing} first_missing={first_missing:x?} checked_to={at:#x}");
        if let (Some(dst), Some(rec)) = (self.active.surfaces.get(&refill.target), self.alias_record(refill.target)) {
            for &(start, stop, writer) in rec.alias.iter().filter(|&&(a, z, _)| a < requested_end && requested.base < z).take(4) {
                let _ = write!(line, " debt={start:#x}..{stop:#x}->{writer:#x}");
                let Some(held) = self.active.surfaces.get(&writer) else { continue };
                for &(mip, y) in rec.cells.iter().take(16) {
                    let Some((a, z)) = dst.cell_span(mip, y) else { continue };
                    let (lo, hi) = (a.max(start).max(requested.base), z.min(stop).min(requested_end));
                    if lo >= hi {
                        continue;
                    }
                    let homes = ledger.homes.pieces(lo, hi);
                    let target_proof = self.unproven_view(refill.target, refill.target, mip, mip, (y, 1));
                    let clip = GuestRange { base: lo, len: hi - lo };
                    let coverage = refill_writeback_coverage(held, dst, mip, y, clip);
                    let _ = write!(line,
                        " L{mip}A{y}={lo:#x}..{hi:#x} retained_target_proof={target_proof:?} homes={:x?} (dest_bytes_from_texels,dest_bytes_in_padding)={coverage:?}",
                        &homes[..homes.len().min(8)]
                    );
                    if let Some(cells) = held.cells_meeting(&[(lo, hi)]) {
                        for (ml, al) in cells.into_iter().take(8) {
                            let key = (writer, ml, al);
                            let proof = self.unproven_view(writer, writer, ml, ml, (al, 1));
                            let writes: Vec<_> = ledger.writers.get(&key).into_iter().flatten().take(8)
                                .map(|&seq| super::super::compute::cmd_name(seq)).collect();
                            let _ = write!(line, " writer_L{ml}A{al}_proof={proof:?} writer_commands={writes:?}");
                        }
                    }
                }
            }
        }
        rows.push(line);
    }

    /// Record the ledger at a mixed color refill seam. An alias debt only
    /// describes its own interval. Other bytes need their own origin.
    #[cold]
    fn trace_mixed_color_seam(&self, target: u64, request: (u64, u64), owner: u64, held: (u64, u64)) {
        use self::ledger::homes::Home;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        static REPORTS: AtomicUsize = AtomicUsize::new(0);
        if REPORTS.load(Relaxed) >= 12 || target == owner {
            return;
        }
        let Some(dst) = self.active.surfaces.get(&target) else { return };
        if dst.aspect != vk::ImageAspectFlags::COLOR {
            return;
        }
        let Some(rec) = self.alias_record(target) else { return };
        let (lo, hi) = (request.0.max(held.0), request.1.min(held.1));
        let index = rec.alias.partition_point(|span| span.1 <= lo);
        let Some(&(start, seam, source)) = index.checked_sub(1).and_then(|i| rec.alias.get(i)) else { return };
        if start >= seam || seam <= request.0 || seam >= lo || lo >= hi
            || rec.alias.get(index).is_some_and(|span| span.0 < lo)
            || REPORTS.fetch_add(1, Relaxed) >= 12
        {
            return;
        }
        let ledger = &self.contents.ledger;
        let (seam_homes, more_seam) = ledger.homes.trace_sample(seam, lo);
        let (overlap_homes, more_overlap) = ledger.homes.trace_sample(lo, hi);
        let cache = self.guest_reads.homes.lock();
        let fills: Vec<_> = seam_homes.iter().chain(&overlap_homes)
            .filter_map(|&(_, _, home, stamp)| {
                (home == Home::Arena).then(|| (stamp, cache.fills.get(&stamp).copied()))
            })
            .collect();
        let mirror = cache.mirrors.get(&(owner, 0)).or_else(|| cache.mirrors.get(&(owner, u32::MAX)))
            .map(|p| (p.image_stamp, p.fill_stamp));
        drop(cache);

        let src = self.active.surfaces.get(&source).map(|e| {
            (e.width, e.height, e.format, e.layers, e.sw_mode, e.slice, e.range)
        });
        let reader = super::super::live::dcc_probe_reader();
        let cmd = super::super::compute::cmd_name(ledger.cmd);
        crate::info!(
            "NFRAME LIVE home_mixed_seam {cmd} reader={reader:x?} target={target:#x} request={request:x?} owner={owner:#x} alias=[{start:#x},{seam:#x})->{source:#x} source={src:x?} seam=({seam:#x},{lo:#x}) homes={seam_homes:x?} more_seam={more_seam} overlap=({lo:#x},{hi:#x}) overlap_homes={overlap_homes:x?} more_overlap={more_overlap} fills={fills:x?} mirror={mirror:x?}"
        );
    }

    fn guest_sync_layers<const COLLECT: bool>(
        &self, arena: &dyn Arena, r: GuestRange, refill: Option<RefillSync>,
    ) -> Result<Vec<(u64, Vec<u32>)>, &'static str> {
        let writers = self.refill_writers(refill);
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
                let start = lo + u64::from(l) * ss;
                if writers.is_some_and(|w| !w.includes(base, start, start + ss)) {
                    continue;
                }
                match self.read_verdict(arena, base, e, l, start, ss, r) {
                    Verdict::Arena => {}
                    Verdict::Image if COLLECT => owed.push(l),
                    Verdict::Image => {}
                    Verdict::AsIs(why) => {
                        if COLLECT {
                            self.note_layer_as_is(why, base, start);
                        }
                    }
                    Verdict::Refuse(n) => {
                        if n == name::IMAGE_TWO_HOMES && self.contents.ledger.home_trace_active() {
                            let site = if COLLECT { "sync_unordered" } else { "preflight_unordered" };
                            self.trace_home_conflict(site, refill.map(|f| f.target), (r.base, end), base,
                                (start, start + ss), Some(l), Some(self.layer_stamp(base, e, l)));
                            if let Some(refill) = refill {
                                if refill.alias_only {
                                    self.trace_owned_alias_arena(arena, refill.target, base, l, start, ss, r);
                                } else {
                                    self.trace_mixed_color_seam(refill.target, (r.base, end), base, (start, start + ss));
                                }
                            }
                        }
                        if let Some(refill) = refill && self.contents.ledger.log_on {
                            self.log_refill_sync_stop(refill, r, base, l, n);
                        }
                        return Err(n);
                    }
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
        } else if let Some(reason) = self.auxiliary_meeting(arena, r, self.refills.refill.refill_sync).map(|(_, why)| why).or_else(|| self.uncovered_hole(arena, r)) {
            rdna::decide!(P, evaluation, "draw.stage.buffer_image_sync.range_refused", Err(reason))
        } else {
            let layers = self.guest_sync_layers::<COLLECT>(arena, r, self.refills.refill.refill_sync);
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
        self.guest_sync_refusal_for(arena, r, None)
    }

    pub(super) fn guest_sync_refusal_for(&self, arena: &dyn Arena, r: GuestRange, refill: Option<RefillSync>) -> Option<&'static str> {
        if r.len == 0 {
            return None;
        }
        // Other observers retain their historical layer-first reporting order.
        self.guest_sync_layers::<false>(arena, r, refill).err()
            .or_else(|| self.auxiliary_meeting(arena, r, refill).map(|(_, why)| why))
            .or_else(|| self.uncovered_hole(arena, r))
    }

    pub(super) fn observe_guest_sync(&self, arena: &dyn Arena, r: GuestRange, evidence: &mut super::super::issue::allwhy::Evidence) {
        self.observe_guest_sync_with::<false>(arena, r, evidence, None);
    }

    /// The guest sync decision of `r` as the native path makes it, and the reasons after it as research lines. The native stop is the
    /// first refusal in the order of the decision this observer stands for: the refill's layer sync (`REFILL`, `decide_sync_requirement`
    /// over `guest_sync_refusal_of`) asks the layers first, then the auxiliary buffers, then the save holes; a reader's sync before it
    /// reads (`sync_to_arena_of` over `guest_sync_predicate`) asks the auxiliary buffers and the save holes first, then the layers. Only
    /// that stop is a failing rule (`Evidence::failure`); every other refusal the walk finds is a research line (`Evidence::research`,
    /// "after native stop at <stop>"), never a failing rule, a root or a sealed outcome. Returns the stop. Cost: run-all only, the walk
    /// it already made plus one small vector of the refused layers.
    pub(super) fn observe_guest_sync_with<const REFILL: bool>(&self, arena: &dyn Arena, r: GuestRange, evidence: &mut super::super::issue::allwhy::Evidence, refill: Option<RefillSync>) -> Option<&'static str> {
        use super::super::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
        if r.len == 0 {
            return None;
        }
        let mut refused_layers: Vec<(&'static str, String)> = Vec::new();
        let writers = self.refill_writers(refill);
        let end = r.base.saturating_add(r.len);
        for base in self.over(r.base, end) {
            let Some(e) = self.active.surfaces.get(&base) else { continue };
            let Some((lo, ss, layers)) = geometry(e) else { continue };
            let first = (r.base.max(lo) - lo) / ss;
            let last = ((end.min(lo + ss * u64::from(layers)).saturating_sub(1)).saturating_sub(lo) / ss).min(u64::from(layers) - 1);
            for layer in (first..=last).map(|l| l as u32) {
                let start = lo + u64::from(layer) * ss;
                if writers.is_some_and(|w| !w.includes(base, start, start + ss)) {
                    continue;
                }
                let mut needs_pipeline = false;
                let answer = self.layer_verdict_with(arena, base, e, layer, || {
                    needs_pipeline = true;
                    true
                });
                if needs_pipeline {
                    evidence.unevaluated("image_guest_sync:msaa_copy_pipeline");
                }
                if let Verdict::Refuse(name) = answer {
                    if REFILL && refused_layers.is_empty() && let Some(refill) = refill && self.contents.ledger.log_on {
                        self.log_refill_sync_stop(refill, r, base, layer, name);
                    }
                    refused_layers.push((name, format!("guest_sync:{base:#x}:layer:{layer}")));
                }
            }
        }
        let auxiliary = self.auxiliary_meeting(arena, r, refill).map(|(_, why)| why);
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
        depthcopy::scoped(io, |io| self.sync_to_arena_in(io, r))
    }

    fn sync_to_arena_in(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let synced = self.sync_layers_in(io, r)?;
        // G487 carry: the metadata of the surfaces the sync gave plain answers keys uncompressed (nothing without carry).
        Ok(synced + self.serve_keys(io, r)?)
    }

    fn sync_layers_in(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let plan = self.guest_sync_check::<true, false>(io.arena, r).value?;
        // G487 carry: a stencil plane the engine cannot lay out is the memory as it is, counted (nothing is given for it).
        if self.refills.refill.refill_sync.is_none() {
            for at in self.carried_stencil(io.arena, r) {
                self.note_layer_as_is(GUEST_DEPTH_UNSERVED_AS_IS, at, at);
            }
        }
        // The stencil planes the range meets whose newest bytes are the aspect's (`alias/stencil_home.rs`): disjoint bytes from the colour and depth layers'.
        let stencil = self.stencil_sync_plan(io.arena, r);
        if plan.is_empty() && stencil.is_empty() {
            return Ok(0);
        }
        if plan.is_empty() {
            self.stencil_sync_run(io, &stencil)?;
            self.note_stencil_synced(&stencil);
            return Ok(stencil.len() as u32);
        }
        if !super::super::gpudetile::tile_available() {
            if !self.carrying() {
                return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
            }
            // G487 carry: a device without the tile kernel (buffer addresses, 8-bit storage through them) cannot build this export at all: the layers are
            // the memory as the game holds it, counted, and the reader still runs.
            for (base, owed) in &plan {
                if let Some((lo, ss, _)) = self.active.surfaces.get(base).and_then(geometry) {
                    for &l in owed {
                        self.note_layer_as_is(GUEST_NO_KERNEL_AS_IS, *base, lo + u64::from(l) * ss);
                    }
                }
            }
            if stencil.is_empty() {
                return Ok(0);
            }
            self.stencil_sync_run(io, &stencil)?;
            self.note_stencil_synced(&stencil);
            return Ok(stencil.len() as u32);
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
            // guest's own, never the rotated ones. (A multisampled repacked layout carries the same rotate bit in the words of `MsaaLayout::plane_words`.)
            let plane = guest_plane(e).map_or(vk::ImageAspectFlags::COLOR, |p| p.0);
            let conv = e.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
            if depth_formats::transfer_refusal(conv, true).is_some() {
                // G487 carry: a device without the depth word kernel cannot build the held-to-guest conversion: this surface's layers are the memory as it is.
                if self.carrying() {
                    for &l in owed {
                        self.note_layer_as_is(GUEST_NO_KERNEL_AS_IS, *base, lo + u64::from(l) * ss);
                    }
                    continue;
                }
                self.trace_depth_failure("guest_transfer", false, || format!("owner={base:#x} request={r:x?} format={:?} conversion={conv:?}", e.format));
                return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
            }
            let mut merged = 0u64;
            let mut first_layer = false;
            let mut layers = Vec::new();
            for &l in owed {
                let range = GuestRange { base: lo + u64::from(l) * ss, len: ss };
                if io.arena.non_resident(range) {
                    return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
                }
                let buf = match io.arena.locate(range) {
                    Ok(buf) => buf,
                    Err(why) => {
                        if let Some(refill) = self.refills.refill.refill_sync && self.contents.ledger.log_on {
                            self.log_refill_writeback_range(io.arena, refill, r, *base, l, range, why);
                        }
                        return Err(name::IMAGE_GPU_WRITTEN_RANGE);
                    }
                };
                let mips = layout.mips.len();
                // The parts of the layer the image owns: the layer less what buffer writes newer than the image's own wrote (a layer none
                // wrote over is one part). Ordered writes only: `layer_verdict` refused the layer otherwise.
                let stamp = self.layer_stamp(*base, e, l);
                // An arena with no write stamps is ordered by the homes table, the same answer `layer_verdict_with` was given.
                let theirs = if io.arena.gpu_written_none_newer(range, stamp) {
                    Vec::new()
                } else if let Some(pieces) = io.arena.gpu_written_newer_pieces(range, stamp) {
                    pieces
                } else {
                    match self.homes_newer_pieces(io.arena, *base, range, stamp) {
                        Some(p) => p,
                        // G487 carry (N2c): an order the homes table cannot give takes the whole range as the arena's (the memory as it stands).
                        None if self.carrying() => vec![(range.base, range.base + range.len)],
                        None => return Err(name::IMAGE_TWO_HOMES),
                    }
                };
                // The bytes another surface's write left over this image's (`images/alias/handoff.rs`) are that surface's image's: it writes
                // them back, this image's own older copy never does, so no byte has two images writing it in an unproven order.
                let theirs = self.alias_spans_into(*base, range, theirs);
                let mine = owned_parts(range, &theirs);
                if mine.is_empty() {
                    continue;
                }
                // A clipped refill cannot clear the save's whole source-layer hole.
                let first_here = l == 0 && (self.refills.refill.refill_sync.is_none_or(|refill| !refill.alias_only) || theirs.is_empty());
                let merged_here = u64::from(!theirs.is_empty() && e.compressed());
                let mut each = Vec::new();
                if let Some(ms) = layout.msaa.as_deref() {
                    // One region a layer, no staging (the fused kernel writes the guest bytes from the image in place); the words of every part
                    // and sample, part-major.
                    let mut words: Vec<[u32; 28]> = Vec::new();
                    let mut given = true;
                    for &(lo, hi) in &mine {
                        match ms.plane_words_all(l, lo, hi) {
                            Some(w) => words.push(w),
                            // G487 carry: words the fused kernel cannot take are the memory's as it is for this layer.
                            None if self.carrying() => {
                                given = false;
                                break;
                            }
                            None => return Err(name::IMAGE_GPU_WRITTEN_RANGE),
                        }
                    }
                    if !given {
                        self.note_levels_as_is(GUEST_NO_KERNEL_AS_IS, *base, range.base, 1);
                        continue;
                    }
                    each.push((Region { mip: 0, layer: l, buffer_offset: 0, width: ms.width, height: ms.height, depth: ms.frags }, words));
                    first_layer |= first_here;
                    merged += merged_here;
                    layers.push((range, buf, each));
                    continue;
                }
                // A level nothing ever wrote into the image is the memory's already (`heldlevels.rs`): it is not copied back.
                let never = self.never_held_mask(*base, e, heldlevels::Reader::Buffer);
                // G487 carry: the levels left as the memory holds them (a volume's tail, a level nothing proved, a layout the kernel's words cannot take) and the
                // reason of the first.
                let mut left: Option<&'static str> = None;
                let mut left_levels = 0u64;
                for mip in 0..mips {
                    if heldlevels::in_mask(never, mip as u32) {
                        continue;
                    }
                    if self.carrying() && let Some(why) = self.carry_level_skip(*base, e, layout, l, mip as u32) {
                        left.get_or_insert(why);
                        left_levels += 1;
                        continue;
                    }
                    let m = &layout.mips[mip];
                    let words: Result<Vec<[u32; 28]>, &'static str> = mine.iter().map(|&(lo, hi)| layout.device_words(mip, l, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)).collect();
                    let words = match words {
                        Ok(words) => words,
                        // G487 carry: a layout the kernel's words cannot take (a slice of 4 GiB or more, a table longer than 2^16, a volume's masks over 8 bits)
                        // is the memory's as it is for that level.
                        Err(_) if self.carrying() => {
                            left.get_or_insert(GUEST_NO_KERNEL_AS_IS);
                            left_levels += 1;
                            continue;
                        }
                        Err(why) => return Err(why),
                    };
                    let depth = layout.thick.as_ref().map_or(1, |t| t.mip_depth[mip]);
                    let region = Region { mip: mip as u32, layer: l, buffer_offset: staged, width: m.texel_w, height: m.texel_h, depth };
                    // (A held 16-bit depth has the held texels first, the guest's texels after them: `depth_formats::guest_offset`.)
                    staged += depth_formats::extra_bytes(conv, &region) + super::super::gpudetile::slot_bytes(words[0][7]);
                    each.push((region, words));
                }
                if let Some(why) = left {
                    self.note_levels_as_is(why, *base, range.base, left_levels);
                }
                // A layer none of whose levels the image gives has no copy region (a copy of no regions is not valid), and the sync wrote nothing of it.
                if each.is_empty() {
                    continue;
                }
                first_layer |= first_here;
                merged += merged_here;
                layers.push((range, buf, each));
            }
            if !layers.is_empty() {
                let msaa = layout.msaa.as_deref().map(|ms| ms.frags);
                copies.push(ToSync { image: e.image, aspect: e.aspect, base: *base, first_layer, plane, conv, merged, msaa, layers });
            }
        }
        if copies.is_empty() {
            if !stencil.is_empty() {
                self.stencil_sync_run(io, &stencil)?;
                self.note_stencil_synced(&stencil);
            }
            return Ok(stencil.len() as u32);
        }
        // A depth or stencil plane read into the staging buffer is graphics-only work (VUID-vkCmdCopyImageToBuffer-commandBuffer-10216: the pool needs GRAPHICS): the
        // offer before anything is recorded (a multisampled image's layers go by `msaamove`, which asks it itself).
        let plane_copy = copies.iter().any(|cp| cp.msaa.is_none() && depthcopy::is_plane(cp.plane));
        if plane_copy {
            depthcopy::gate(&*io.rec)?;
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
        if plane_copy {
            depthcopy::open(&mut *io.rec)?;
        }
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
        if !stencil.is_empty() {
            self.stencil_sync_run(io, &stencil)?;
            self.note_stencil_synced(&stencil);
        }
        Ok((copies.len() + stencil.len()) as u32)
    }

    /// The stencil layers of `plan` went out as guest bytes: this frame's sync counts, and the census row `image_guest_bytes_compressed_as_plain` for a plane with HTILE
    /// (the engine keeps no compression: its aspect is the plain stencil, as for the depth plane). Cost: one pass over the plan; nothing when it is empty.
    fn note_stencil_synced(&mut self, plan: &[alias::stencil_home::StencilSync]) {
        for s in plan {
            let Some(plane) = self.active.surfaces.get(&s.base).and_then(|e| e.depth_layout).and_then(|d| d.stencil) else { continue };
            let layers = s.layers.len() as u64;
            self.guest_reads.syncs[0] += 1;
            self.guest_reads.syncs[1] += layers;
            self.guest_reads.syncs[2] += layers * plane.slice_stride();
            if self.census_on() && !plane.is_plain() {
                let plain = &self.recorders.counts.plain;
                plain.set(plain.get() + layers);
            }
        }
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
    use ash::vk::Handle as _;
    use std::sync::Arc;

    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }

    struct OrderedFills(u64);

    impl Arena for OrderedFills {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no scratch transfer") }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn ordered_fill(&self, fill: issue::seam::RecordedFill, _: GuestRange) -> bool { fill.point.version <= self.0 }
    }

    #[derive(Default)]
    struct ClearRecorder(Vec<(u32, u32, u32, u32)>);

    impl Recorder for ClearRecorder {
        fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(1) }
        fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("no scratch buffer") }
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, usage: Use) { assert_eq!(usage, Use::TransferDst); }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { panic!("no CP write") }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { panic!("no CP copy") }
        fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { panic!("no CP fill") }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { panic!("no readback") }
        fn clear_color_image(&mut self, _: vk::CommandBuffer, _: vk::Image, range: vk::ImageSubresourceRange, value: vk::ClearColorValue) {
            self.0.push((range.base_mip_level, range.base_array_layer, range.layer_count, unsafe { value.uint32[0] }));
        }
    }

    fn publish_fixture_fill(images: &mut CensusImages, range: GuestRange, version: u64, word: u32) {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        let fill = RecordedFill {
            at: At { queue: 0, submit: 1, packet: version * 4, seq: version }, range, word,
            point: FillPoint {
                start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                slot: 0, batch: 7, version,
                buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: range.len },
            },
        };
        images.set_command(fill.at.cmd());
        let mut recorder = ClearRecorder::default();
        let mut io = Io { arena: &OrderedFills(version), rec: &mut recorder, holes: &mut Sink };
        images.dispatch_fill(&mut io, range, word, None, Some(fill), None);
        assert!(recorder.0.is_empty());
    }

    impl CensusImages {
        pub(crate) fn package_c_four_layer_fill() {
            let base = BASE;
            let layout = layout_of(27, 20, 2560, 1440, 1, 4);
            let stride = layout.slice_size;
            let mut target = entry(base, layout, 1, 4);
            target.image = vk::Image::from_raw(12);
            target.format = vk::Format::R32_UINT;
            (target.width, target.height) = (2560, 1440);
            target.incomplete = true;
            let mut images = GuestDepthFixture(CensusImages::with_diagnostics());
            images.track_writers();
            images.retirement.live_retire = true;
            images.surf_insert(base, target);
            let overlap = base + stride / 2;
            let prior = entry(overlap, layout_of(27, 71, 1280, 720, 1, 1), 1, 1);
            images.surf_insert(overlap, prior);
            images.contents.ledger.record_levels(overlap, 0, 0, (0, 1));
            images.contents.ledger.record_levels(base, 0, 0, (0, 4));
            for layer in 0..2 {
                let key = (base, 0, layer);
                images.contents.ledger.unprove_cell(&key);
                assert!(images.contents.ledger.dropped.contains(&key));
            }
            let cell = |layer| GuestRange { base: base + layer * stride, len: stride };
            for layer in 0..4 {
                publish_fixture_fill(&mut images, cell(layer), layer + 1, 0);
            }
            // This color attachment footprint straddles two independent
            // game fills. The first receipt alone cannot supply its load.
            let cross = GuestRange { base: base + stride / 2, len: stride };
            assert_eq!(images.refill_clear_word(&OrderedFills(1), cross), None);
            assert_eq!(images.refill_clear_word(&OrderedFills(2), cross), Some(0));
            let plan = |images: &CensusImages| images.refill_plan(&OrderedFills(4), base, (0, 0), (0, 4),
                TransferCaps::default(), &|| false).unwrap().unwrap();
            let mut recorder = ClearRecorder::default();
            let pending = plan(&images);
            let mut io = Io { arena: &OrderedFills(3), rec: &mut recorder, holes: &mut Sink };
            assert_eq!(images.refill_run(&mut io, base, pending), Err(name::IMAGE_TWO_HOMES));
            assert!(recorder.0.is_empty());
            let words = [(base >> 8) as u32, 0xc140_0000, 0x0167_c27f, 0xd1b0_0204, 3, 0x0070_0000, 0, 0];
            let mut io = Io { arena: &OrderedFills(4), rec: &mut recorder, holes: &mut Sink };
            images.refill_for_texture(&mut io, &words, false, ImageUses { fetch: true, ..ImageUses::default() }, None).unwrap();
            assert_eq!(recorder.0, [(0, 0, 4, 0)]);
            assert!((0..4).all(|layer| images.contents.ledger.cover_full(&(base, 0, layer))));
            images.contents.ledger.record_levels(overlap, 0, 0, (0, 1));
            assert_eq!(images.refill_clear_word(&OrderedFills(4), cell(0)), None);
            assert_eq!(images.refill_clear_word(&OrderedFills(4), cell(3)), Some(0));
            images.memory_written(GuestRange { base: cell(3).base, len: 4 });
            assert_eq!(images.refill_clear_word(&OrderedFills(4), cell(3)), None);
        }

        pub(crate) fn package_c_volume_refill(
            full: Vec<(u32, CoverRect)>, shortened: Vec<(u32, CoverRect)>, uncovered: Vec<(u32, CoverRect)>,
        ) {
            let words = [(BASE >> 8) as u32, 0xc140_0000, 0x0005_8009, 0xa090_0004, 8, 0x0070_0000, 0, 0];
            let usage = ImageUses { store: true, ..ImageUses::default() };
            let spec = texture_spec_view(&words, false, usage, true).unwrap();
            assert_eq!((spec.t.width, spec.t.height, spec.depth), (40, 23, 9));
            let mut volume = entry(BASE, spec.layout.unwrap(), 1, 1);
            volume.format = spec.format;
            (volume.width, volume.height, volume.depth, volume.volume, volume.dcc) = (40, 23, 9, true, true);
            let mut images = CensusImages::with_diagnostics();
            images.surf_insert(BASE, volume);
            images.refill_mark_cells(BASE, &BTreeSet::from([(0, 0)]));
            let mut rec = ClearRecorder::default();
            let mut io = Io { arena: &OrderedFills(0), rec: &mut rec, holes: &mut Sink };
            for partial in [shortened, uncovered] {
                images.refill_overwrite(&words, &|| partial.clone());
                assert!(images.refills.refill.armed.is_empty());
                assert_eq!(images.refill_for_texture(&mut io, &words, true, usage, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
                images.refill_overwritten(BASE, 0, &|| partial.clone());
                assert!(images.refill_view_owed(BASE, (0, 0), (0, 1)));
            }
            // A read/write binding gets no arming from the dispatch proof.
            assert_eq!(images.refill_for_texture(&mut io, &words, true, usage, None), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
            images.refill_overwrite(&words, &|| full.clone());
            assert_eq!(images.refills.refill.armed_volume, Some(words));
            assert!(!images.volume_overwrite_armed(&words, true, ImageUses { fetch: true, ..usage }));
            images.refill_for_texture(&mut io, &words, true, usage, None).unwrap();
            assert!(images.refill_view_owed(BASE, (0, 0), (0, 1)));
            images.refill_overwritten(BASE, 0, &|| full.clone());
            assert!(!images.refill_view_owed(BASE, (0, 0), (0, 1)));
            assert!(rec.0.is_empty());
        }

        pub(crate) fn package_c_attachment_refill(fog: bool) {
            use crate::gpu::native_frame::resource::{Batch, Coverage, ImageId, Operation, Region, Resource, Timeline, WriteDeclaration};
            let mut images = GuestDepthFixture(CensusImages::with_diagnostics());
            let (format, width, height, layers) = if fog { (71, 214, 120, 72) } else { (20, 2560, 1440, 4) };
            let layout = layout_of(27, format, width, height, 1, layers);
            let offset = if fog { layout.slice_size * 48 } else { 0x8f0000 };
            let mut prior = entry(BASE, layout, 1, layers);
            prior.format = if fog { vk::Format::R16G16B16A16_SFLOAT } else { vk::Format::R32_UINT };
            (prior.width, prior.height) = (width, height);
            images.surf_insert(BASE, prior);

            let base = BASE + offset;
            let layout = layout_of(27, 71, 1280, 720, 1, 1);
            let mut target = entry(base, layout, 1, 1);
            target.image = vk::Image::from_raw(12);
            target.format = vk::Format::R16G16B16A16_SFLOAT;
            (target.width, target.height, target.dcc) = (1280, 720, true);
            let (start, end) = target.cell_span(0, 0).unwrap();
            images.surf_insert(base, target);
            images.refill_mark_cells(base, &BTreeSet::from([(0, 0)]));

            let extent = vk::Extent3D { width: 1280, height: 720, depth: 1 };
            let surface = Surface {
                base, image: vk::Image::from_raw(12), view: vk::ImageView::from_raw(13),
                format: vk::Format::R16G16B16A16_SFLOAT, extent,
                aspect: vk::ImageAspectFlags::COLOR, image_aspect: vk::ImageAspectFlags::COLOR,
            };
            let at = At { queue: 0, submit: 1, packet: 4, seq: 1 };
            images.set_command(at.cmd());
            let mut rec = ClearRecorder::default();
            let mut io = Io { arena: &OrderedFills(0), rec: &mut rec, holes: &mut Sink };
            let mut output = WriteDeclaration {
                op: Operation { at, batch: Batch { timeline: Timeline::Queue(0), value: 1 }, recording: io.rec.recording(), ordinal: 0 },
                output: 0, usage: Use::Color,
                reach: Region {
                    resource: Resource::Image {
                        id: ImageId { logical: 2, incarnation: 2 }, surface, span: Span { base, lo: 0, hi: 0, first: 0, count: 1 },
                    },
                    bytes: GuestRange { base: start, len: end - start }, rect: None, z: None, samples: None,
                },
                load: Coverage::None, overwrite: Coverage::Whole,
            };
            for (load, overwrite) in [
                (Coverage::Whole, Coverage::Whole),
                (Coverage::None, Coverage::Texels { rect: (0, 0, 1279, 720), extent: (1280, 720) }),
                (Coverage::None, Coverage::Whole),
            ] {
                output.load = load;
                output.overwrite = overwrite;
                let result = images.refill_for_draw_target_with_overwrite(&mut rdna::seal::Evaluation::off(),
                    &mut io, base, 0, (0, 1), None, Some(&output));
                let expected = if load == Coverage::None && overwrite == Coverage::Whole { Ok(()) }
                    else { Err(name::IMAGE_GUEST_BYTES_COMPRESSED) };
                assert_eq!(result, expected);
                assert!(images.refill_view_owed(base, (0, 0), (0, 1)), "binding must not publish pixels");
            }
            output.op.recording += 1;
            assert_eq!(images.refill_for_draw_target_with_overwrite(&mut rdna::seal::Evaluation::off(),
                &mut io, base, 0, (0, 1), None, Some(&output)), Err(name::IMAGE_GUEST_BYTES_COMPRESSED));
            images.mark_written_cover_with(base, 0, 0, (0, 1), Must::Whole, false);
            assert!(!images.refill_view_owed(base, (0, 0), (0, 1)));
            assert!(images.contents.ledger.cover_full(&(base, 0, 0)));
            assert!(rec.0.is_empty());
        }

        pub(crate) fn package_c_metadata_reads() {
            let (mut images, _, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT, false, true);
            images.track_writers();
            let (base, len) = images.active.surfaces[&BASE].metadata_range().unwrap();
            let full = GuestRange { base: base - 4, len: len + 8 };
            let first = GuestRange { base, len: len / 2 };
            let second = GuestRange { base: base + first.len, len: len - first.len };
            let refusal = Some(name::IMAGE_GUEST_BYTES_COMPRESSED);
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(2), full), refusal);
            publish_fixture_fill(&mut images, first, 1, 0x1234_5678);
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(2), full), refusal);
            publish_fixture_fill(&mut images, second, 2, 0x8765_4321);
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(1), full), refusal);
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(2), full), None);
            assert!(!images.guest_sync_owed_of(&OrderedFills(2), full));
            let mut words = Vec::new();
            images.visit_fill_cover(&OrderedFills(2), base, base + len, 0, |word| {
                words.push(word);
                Ok(())
            }).unwrap();
            assert_eq!(words, [0x1234_5678, 0x8765_4321]);
            images.memory_written(GuestRange { base, len: 4 });
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(2), full), refusal);
            assert_eq!(images.guest_sync_refusal_of(&OrderedFills(2), second), None);
        }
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
            view2d_ok: false,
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
            carried: Vec::new(),
            stencil_served: None,
            stencil_tiled: false,
            stencil_sw_mode: 0,
            depth_layout: None,
            depth_contents: None,
            samples: 1,
            msaa_storage: false,
            msaa_attach: false,
            feedback: Feedback::No,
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
    fn refill_writeback_probe_distinguishes_image_texels_from_padding() {
        let source_base = 0x10e1830000;
        let target = 0x10e1fb0000;
        let mut writer = entry(source_base, layout_of(27, 56, 1920, 1080, 1, 1), 1, 1);
        writer.dcc = true;
        writer.width = 1920;
        writer.height = 1080;
        let mut dst = entry(target, layout_of(9, 71, 1920, 1080, 6, 1), 6, 1);
        dst.format = vk::Format::R16G16B16A16_SFLOAT;
        dst.width = 1920;
        dst.height = 1080;
        let (source_lo, source_len) = writer.range.unwrap();
        let source_end = source_lo + source_len;
        assert_eq!(source_end, 0x10e20a0000);
        let (l2, l2end) = dst.cell_span(2, 0).unwrap();
        let (l3, l3end) = dst.cell_span(3, 0).unwrap();
        assert_eq!((l2, l2end, l3, l3end), (0x10e2040000, 0x10e2180000, 0x10e1fe0000, 0x10e2040000));
        let l3_clip = GuestRange { base: l3, len: l3end - l3 };
        assert_eq!(refill_writeback_coverage(&writer, &dst, 2, 0, GuestRange { base: l2, len: source_end - l2 }),
            Some((20_608 * 8, 26_496 * 8)));
        // Across identical layouts every read position is supplied, including at the edge.
        assert_eq!(refill_writeback_coverage(&dst, &dst, 3, 0, l3_clip), Some((240 * 135 * 8, 0)));

        let mut s = CensusImages::with_diagnostics();
        let requested = GuestRange { base: target, len: dst.slice.unwrap() };
        s.surf_insert(source_base, writer);
        s.surf_insert(target, dst);
        s.alias_owe(source_base, target, &[(l3, l3end)], [(3, 0)].into());
        let arena = Stamped::new(source_base, 0, Vec::new());
        let refill = RefillSync { target, alias_only: true };
        let range = GuestRange { base: source_base, len: source_len };
        s.log_writers();
        for _ in 0..2 {
            s.log_refill_writeback_range(&arena, refill, requested, source_base, 0, range, hole::ARENA_GAP);
        }
        {
            let notes = s.contents.ledger.checks.borrow();
            let rows = &notes[&target];
            assert_eq!(rows.len(), 1);
            assert!(rows[0].contains("locate=0x10e1830000..0x10e20a0000 reason=arena_gap"));
            assert!(rows[0].contains("blocks_located=0 blocks_missing=135"));
            assert!(rows[0].contains("L3A0=0x10e1fe0000..0x10e2040000"));
            assert!(rows[0].contains(&format!("(dest_bytes_from_texels,dest_bytes_in_padding)=Some(({}, {}))", 15_120 * 8, 17_280 * 8)));
        }
        done(s);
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

    #[test]
    fn alias_refill_keeps_its_proven_colour_over_a_lost_stencil() {
        use super::super::ledger::homes::Home;
        let (mut s, arena, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
        let stencil = s.own_stencil_plane(BASE).unwrap().base;
        let target = stencil - 0x10000;
        let layout = layout_of(0, 56, 256, 128, 1, 1);
        let r = GuestRange { base: target, len: layout.slice_size };
        assert_eq!(r.len, 0x20000);
        let mut dst = entry(target, layout, 1, 1);
        (dst.width, dst.height) = (256, 128);
        s.surf_insert(target, dst);
        let writer = target + 0x4000;
        s.surf_insert(writer, entry(writer, layout_of(0, 56, 64, 64, 1, 1), 1, 1));
        s.contents.ledger.record_levels(target, 0, 0, (0, 1));
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.stencil_lose_layers(BASE, 0..2);
        let own = Home::Cell { base: target, level: 0, layer: 0 };
        s.contents.ledger.homes.put(target, target + r.len, own, 1);
        s.contents.ledger.homes.put(writer, writer + 0x4000, Home::Cell { base: writer, level: 0, layer: 0 }, 2);
        s.alias_owe(writer, target, &[(writer, writer + 0x4000)], [(0, 0)].into());
        let refill = RefillSync { target, alias_only: true };
        let denied = Some(name::IMAGE_GUEST_DEPTH_UNSERVED);
        assert_eq!(s.guest_sync_refusal_of(&arena, r), denied);
        assert_eq!(s.guest_sync_refusal_for(&arena, r, Some(refill)), None);
        assert!(s.guest_sync_owed_for(&arena, r, Some(refill)));
        let mut evidence = crate::gpu::native_frame::issue::allwhy::Evidence::default();
        assert_eq!(s.observe_guest_sync_with::<true>(&arena, r, &mut evidence, Some(refill)), None);
        s.refills.refill.sync_for = Some(target);
        s.refills.refill.refill_sync = Some(refill);
        let plan = s.guest_sync_check::<true, false>(&arena, r).value.unwrap();
        assert!(plan.iter().any(|(b, _)| *b == target));
        assert!(plan.iter().any(|(b, _)| *b == writer));
        assert!(s.stencil_sync_plan(&arena, r).is_empty());
        s.refills.refill.refill_sync = None;
        s.refills.refill.sync_for = None;
        // A later buffer write, one unknown byte or an actual stencil debt retains the refusal.
        let later = Stamped::new(target, r.len as usize, Vec::new());
        later.w.add(stencil, stencil + 1);
        assert_eq!(s.guest_sync_refusal_for(&later, r, Some(refill)), denied);
        s.contents.ledger.homes.put(stencil, stencil + 1, Home::Unknown(hole::READ_BEFORE_WRITE), 3);
        assert_eq!(s.guest_sync_refusal_for(&arena, r, Some(refill)), denied);
        s.contents.ledger.homes.put(stencil, stencil + 1, own, 4);
        s.alias_owe(BASE, target, &[(stencil, stencil + 1)], [(0, 0)].into());
        assert_eq!(s.guest_sync_refusal_for(&arena, r, Some(refill)), denied);
    }

    #[test]
    fn ordinary_refill_exports_its_colour_over_a_lost_stencil() {
        use super::super::ledger::homes::Home;
        let (mut s, arena, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
        let stencil = s.own_stencil_plane(BASE).unwrap().base;
        let target = stencil - 0x10000;
        let layout = layout_of(0, 56, 256, 128, 1, 1);
        let range = GuestRange { base: target, len: layout.slice_size };
        let mut dst = entry(target, layout, 1, 1);
        (dst.width, dst.height) = (256, 128);
        s.surf_insert(target, dst);
        s.contents.ledger.record_levels(target, 0, 0, (0, 1));
        s.stencil_lose_layers(BASE, 0..2);
        let home = Home::Cell { base: target, level: 0, layer: 0 };
        s.contents.ledger.homes.put(target, target + range.len, home, 1);
        let denied = Some(name::IMAGE_GUEST_DEPTH_UNSERVED);
        let refill = RefillSync { target, alias_only: false };
        // The aspect lost the layer and this recorded colour cell wrote every byte of it since (the homes name it), with no debt owed over them
        // (the alias test above keeps the loss for a debt). No reader is refused by the aspect: the cell's own verdict is the sync's export, so
        // the colour is carried to the arena rather than dropped, and the aspect copies nothing. A plain reader and the refill give the same plan.
        assert_eq!(s.guest_sync_refusal_of(&arena, range), None);
        assert!(s.guest_sync_owed_of(&arena, range));
        assert_eq!(s.guest_sync_check::<true, false>(&arena, range).value, Ok(vec![(target, vec![0])]));
        assert!(s.stencil_sync_plan(&arena, range).is_empty());
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), None);
        assert!(s.guest_sync_owed_for(&arena, range, Some(refill)));
        s.refills.refill.sync_for = Some(target);
        s.refills.refill.refill_sync = Some(refill);
        assert_eq!(s.guest_sync_check::<true, false>(&arena, range).value, Ok(vec![(target, vec![0])]));
        assert!(s.stencil_sync_plan(&arena, range).is_empty());
        s.refills.refill.refill_sync = None;
        s.refills.refill.sync_for = None;

        // Negative: one byte of the layer no cell wrote is not the cell's colour: the loss stands for the reader and the refill alike.
        s.contents.ledger.homes.put(stencil, stencil + 1, Home::Unknown(hole::READ_BEFORE_WRITE), 2);
        assert_eq!(s.guest_sync_refusal_of(&arena, range), denied);
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), denied);
        s.contents.ledger.homes.put(stencil, stencil + 1, home, 3);
        assert_eq!(s.guest_sync_refusal_of(&arena, range), None);
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), None);

        // The refill's own ownership gate wants no other held image over the bytes. An image nothing recorded holds only the arena's older bytes
        // and claims none of them (the homes' order), so it changes no verdict; the gate itself still refuses it.
        assert!(s.refill_owns_stencil_overlap(&arena, range, BASE, refill, |_, _| false));
        s.surf_insert(stencil, entry(stencil, layout_of(0, 56, 64, 64, 1, 1), 1, 1));
        assert!(!s.refill_owns_stencil_overlap(&arena, range, BASE, refill, |_, _| false));
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), None);
        assert_eq!(s.guest_sync_check::<true, false>(&arena, range).value, Ok(vec![(target, vec![0])]));

        // Negative: that image holds the newest home of the byte, but no command of it ran: no producer is proven, the loss stands.
        s.contents.ledger.homes.put(stencil, stencil + 1, Home::Cell { base: stencil, level: 0, layer: 0 }, 4);
        assert_eq!(s.guest_sync_refusal_of(&arena, range), denied);
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), denied);

        // Negative: the colour cell's proof was taken by a later write (dropped): it is no producer of the bytes either.
        s.contents.ledger.homes.put(stencil, stencil + 1, home, 5);
        s.contents.ledger.unprove_cell(&(target, 0, 0));
        assert!(s.guest_sync_refusal_of(&arena, range).is_some());
        assert!(s.guest_sync_refusal_for(&arena, range, Some(refill)).is_some());
    }

    /// A cell home names where a writer reached, not what it left: with every writer of the cell refused (`recorded` unset, live
    /// pm11ci gfx#887247) the refill holds no current colour over the lost stencil layer, so the overlap stays refused. Recorded, it is owned.
    #[test]
    fn refill_over_a_lost_stencil_needs_its_recorded_colour() {
        use super::super::ledger::homes::Home;
        let (mut s, arena, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
        let stencil = s.own_stencil_plane(BASE).unwrap().base;
        let target = stencil - 0x10000;
        let layout = layout_of(0, 56, 256, 128, 1, 1);
        let range = GuestRange { base: target, len: layout.slice_size };
        let mut dst = entry(target, layout, 1, 1);
        (dst.width, dst.height) = (256, 128);
        s.surf_insert(target, dst);
        s.stencil_lose_layers(BASE, 0..2);
        s.contents.ledger.homes.put(target, target + range.len, Home::Cell { base: target, level: 0, layer: 0 }, 1);
        let refill = RefillSync { target, alias_only: false };
        assert!(!s.refill_owns_stencil_overlap(&arena, range, BASE, refill, |_, _| false));
        assert!(s.guest_sync_refusal_for(&arena, range, Some(refill)).is_some());
        s.contents.ledger.record_levels(target, 0, 0, (0, 1));
        assert!(s.refill_owns_stencil_overlap(&arena, range, BASE, refill, |_, _| false));
        assert_eq!(s.guest_sync_refusal_for(&arena, range, Some(refill)), None);
    }

    /// A lost stencil layer whose every byte a recorded colour cell of another held surface wrote since (pm11gi-layers77 gfx#890347: the
    /// R16G16B16A16 cell 0x10c0170000 over the D32S8 plane of 0x10c0560000) has no byte in the aspect: the cell's own verdict decides. A
    /// refused cell names its own writer; an arena piece or a cell nothing recorded keeps the loss.
    #[test]
    fn lost_stencil_layer_homed_in_a_foreign_cell_defers_to_the_cell() {
        use crate::gpu::native_frame::images::alias::stencil_home::StencilLayer;
        use super::super::ledger::homes::Home;
        for case in ["recorded", "refused", "arena", "unrecorded"] {
            let (mut s, arena, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
            let lr = s.active.surfaces[&BASE].depth_layout.and_then(|d| d.stencil).and_then(|p| p.layer_range(0)).unwrap();
            let target = s.own_stencil_plane(BASE).unwrap().base - 0x10000;
            let mut dst = entry(target, layout_of(0, 56, 256, 128, 1, 1), 1, 1);
            (dst.width, dst.height) = (256, 128);
            s.surf_insert(target, dst);
            s.stencil_lose_layers(BASE, 0..2);
            s.contents.ledger.homes.put(lr.base, lr.base + lr.len, Home::Cell { base: target, level: 0, layer: 0 }, 1);
            match case {
                "recorded" => s.contents.ledger.record_levels(target, 0, 0, (0, 1)),
                "refused" => {
                    s.contents.ledger.record_levels(target, 0, 0, (0, 1));
                    s.contents.ledger.refuse_levels(target, 0, 0, (0, 1));
                }
                "arena" => {
                    s.contents.ledger.record_levels(target, 0, 0, (0, 1));
                    s.contents.ledger.homes.put(lr.base, lr.base + lr.len / 2, Home::Arena, 2);
                }
                _ => {}
            }
            let state = s.stencil_layer_state(&arena, BASE, &s.active.surfaces[&BASE], 0);
            let aux = s.stencil_aux_refusal(&arena, BASE, lr).map(|(_, why)| why);
            match case {
                "recorded" => {
                    assert_eq!(state, StencilLayer::Elsewhere, "{case}");
                    assert_eq!(aux, None, "{case}");
                }
                "refused" => {
                    let StencilLayer::Refuse(named) = state else { panic!("{case}: {state:?}") };
                    assert_ne!(named, name::IMAGE_GUEST_DEPTH_UNSERVED, "{case}");
                    assert_eq!(aux, Some(named), "{case}");
                }
                _ => {
                    assert_eq!(state, StencilLayer::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED), "{case}");
                    assert_eq!(aux, Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "{case}");
                }
            }
        }
    }

    /// The probe of a lost stencil layer names how the ledger stands on the colour cell that homes it (stencil80, pm11ii gfx#898419: cell
    /// 0x10c0170000 home stamp 0x40e16 over a latest recorded store of 0x40a8b), so a refusal tells a producer that ran from one that did not.
    /// Only a cell a command that ran wrote is a producer; a dropped, refused or never recorded cell keeps the refusal.
    #[test]
    fn lost_stencil_probe_names_the_standing_of_the_homing_cell() {
        use crate::gpu::native_frame::images::alias::stencil_home::StencilLayer;
        use super::super::ledger::homes::Home;
        for case in ["recorded", "refused", "dropped", "unrecorded"] {
            let (mut s, arena, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
            let lr = s.active.surfaces[&BASE].depth_layout.and_then(|d| d.stencil).and_then(|p| p.layer_range(0)).unwrap();
            let target = s.own_stencil_plane(BASE).unwrap().base - 0x10000;
            let mut dst = entry(target, layout_of(0, 56, 256, 128, 1, 1), 1, 1);
            (dst.width, dst.height) = (256, 128);
            s.surf_insert(target, dst);
            s.stencil_lose_layers(BASE, 0..2);
            s.contents.ledger.homes.put(lr.base, lr.base + lr.len, Home::Cell { base: target, level: 0, layer: 0 }, 1);
            match case {
                "recorded" => s.contents.ledger.record_levels(target, 0, 0, (0, 1)),
                "refused" => {
                    s.contents.ledger.record_levels(target, 0, 0, (0, 1));
                    s.contents.ledger.refuse_levels(target, 0, 0, (0, 1));
                }
                "dropped" => {
                    s.contents.ledger.record_levels(target, 0, 0, (0, 1));
                    s.contents.ledger.unprove_cell(&(target, 0, 0));
                }
                _ => {}
            }
            assert_eq!(s.stencil_cell_standing((target, 0, 0)), case);
            let trace = s.trace_stencil_layer_homes(&s.active.surfaces[&BASE], 0, Some(lr));
            assert!(trace.contains(&format!("\"{case}\"")), "{case}: {trace}");
            let state = s.stencil_layer_state(&arena, BASE, &s.active.surfaces[&BASE], 0);
            assert_eq!(state == StencilLayer::Elsewhere, case == "recorded", "{case}: {state:?}");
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
        assert_eq!(name::LAUNCH_ROWS.map(|n| row(&s, n)), [Some(3), Some(1), Some(1), Some(1), Some(2), Some(0), Some(0), Some(0), Some(0), Some(0), Some(0)]);
        assert_eq!((name::DISPATCH_ORDERED_APPEND_NOOP, name::DISPATCH_TUNNEL_NOOP), ("dispatch_ordered_append_noop", "dispatch_tunnel_noop"));
        assert_eq!((name::DISPATCH_ORDER_ANY_VALID, name::COMPUTE_SHADER_EN_CLEAR_NOOP, name::DISPATCH_START_PAST_END), ("dispatch_order_any_valid", "compute_shader_en_clear_noop", "dispatch_start_past_end"));
        s.frame_census.launch_counts = [0; 11]; // (`begin_frame` does this with the other counts)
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

    #[test]
    fn dispatch_fill_two_homes_needs_exact_ordered_pieces() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use ash::vk::Handle;
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        let mut s = CensusImages::with_diagnostics();
        s.track_writers();
        let base = 0x10cc3f0000;
        let layout = layout_of(27, 71, 1280, 720, 1, 1);
        let mut e = entry(base, layout, 1, 1);
        // The plan uses the owner's real layer stride and the two adjacent writer ranges.
        let owner = GuestRange { base, len: 0x780000 };
        e.width = 1280;
        e.height = 720;
        e.format = vk::Format::R16G16B16A16_SFLOAT;
        assert_eq!(e.range, Some((base, owner.len)));
        e.bound_writer = Some((0, 2073));
        s.surf_insert(base, e);
        s.contents.ledger.record_levels_must(base, 0, 0, (0, 1), &Must::Nothing);
        s.contents.ledger.refused.insert((base, 0, 0));
        let a = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
        let b = GuestRange { base: a.base + a.len, len: a.len };
        let left = GuestRange { base, len: b.base - base };
        let right = GuestRange { base: b.base, len: owner.len - left.len };
        let refusal = Some(name::IMAGE_TWO_HOMES);
        let mut rec = NoteRecorder::default();
        let mut io = Io { arena: &Reader(2), rec: &mut rec, holes: &mut Sink };
        // Reproduce the original split notification path. Matching fill tables
        // and two Arena declarations do not supply recorded batch receipts.
        for r in [a, b] {
            s.memory_written(r);
            s.meta_filled(r, 0);
            s.memory_filled(&mut io, r, 0);
        }
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), owner), refusal);
        let make = |seq, range: GuestRange, word, version| RecordedFill {
            at: At { queue: 0, submit: 14, packet: seq * 4, seq }, range, word,
            point: FillPoint {
                start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                slot: 0, batch: 7, version,
                buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: range.len },
            },
        };
        let first = make(2635, a, 0, 1);
        s.set_command(first.at.cmd());
        s.dispatch_fill(&mut io, a, 0, Some(0), Some(first), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), left), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), a), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal);
        let second = make(2647, b, 0x1122_3344, 2);
        s.set_command(second.at.cmd());
        s.dispatch_fill(&mut io, b, second.word, None, Some(second), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal);
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), owner), None);
        assert!(!s.guest_sync_owed_of(&Reader(2), owner));
        assert!(s.guest_sync_layers::<true>(&Reader(2), owner, None).unwrap().is_empty());
        assert!(s.contents.ledger.refused.contains(&(base, 0, 0)));
        let cut = GuestRange { base: b.base - 1, len: 1 };
        s.memory_written(cut);
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), owner), refusal);
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), right), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), GuestRange { len: left.len - 1, ..left }), None);
        let stale = make(2648, b, 0, 2);
        s.set_command(stale.at.cmd());
        s.memory_written(GuestRange { base: b.base, len: 1 });
        s.dispatch_fill(&mut io, b, 0, Some(0), Some(stale), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), right), refusal);
        assert!(rec.0.is_empty());
        s.memory_write_unknown();
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), GuestRange { len: left.len - 1, ..left }), refusal);
        done(s);
    }

    #[test]
    fn dispatch_fill_publishes_before_a_derived_image_clear_changes_batch() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};

        struct Ordered(bool);
        impl Arena for Ordered {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, _: RecordedFill, _: GuestRange) -> bool { self.0 }
        }

        struct RecorderThatSplits {
            batch: u64,
            word: Option<(GuestRange, u32, u64)>,
        }
        impl Recorder for RecorderThatSplits {
            fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
            fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) { self.batch += 1; }
            fn publish_arena_word(&mut self, fill: RecordedFill, home: u64) {
                assert_eq!(self.batch, fill.point.batch, "the fill's batch is still open");
                assert!(self.word.replace((fill.range, fill.word, home)).is_none());
            }
            fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("no buffer commands") }
            fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { panic!("no CP writes") }
            fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { panic!("no CP copies") }
            fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { panic!("no CP fills") }
            fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { panic!("no readback") }
        }

        for (ordered, with_receipt, want_clear) in [(true, true, true), (false, true, false), (true, false, true)] {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            let layout = layout_of(27, 56, 64, 64, 1, 1);
            let range = GuestRange { base: BASE, len: layout.slice_size };
            let mut e = entry(BASE, layout, 1, 1);
            e.touched = s.contents.frame_no;
            s.surf_insert(BASE, e);
            let at = At { queue: 0, submit: 1, packet: 4, seq: 1 };
            let mut rec = RecorderThatSplits { batch: 7, word: None };
            let fill = RecordedFill {
                at, range, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: rec.batch, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::null(), offset: 0, len: range.len },
                },
            };
            s.set_command(at.cmd());
            let mut io = Io { arena: &Ordered(ordered), rec: &mut rec, holes: &mut Sink };
            s.dispatch_fill(&mut io, range, 0, Some(0), with_receipt.then_some(fill), None);
            assert_eq!(rec.batch, 7 + u64::from(want_clear));
            if ordered && with_receipt {
                let stamp = s.contents.ledger.homes.single_arena_stamp(range.base, range.base + range.len).unwrap();
                assert_eq!(rec.word, Some((range, 0, stamp)));
            } else {
                assert_eq!(rec.word, None);
            }
            done(s);
        }
    }

    #[test]
    fn fill_cover_names_the_first_failed_predicate_for_a_bound_refused_owner() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use ash::vk::Handle;
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        let mut s = CensusImages::with_diagnostics();
        s.track_writers();
        let base = 0x10cc3f0000;
        let layout = layout_of(27, 71, 1280, 720, 1, 1);
        let mut e = entry(base, layout, 1, 1);
        e.width = 1280;
        e.height = 720;
        e.format = vk::Format::R16G16B16A16_SFLOAT;
        e.bound_writer = Some((0, 2073));
        s.surf_insert(base, e);
        s.contents.ledger.record_levels_must(base, 0, 0, (0, 1), &Must::Nothing);
        s.contents.ledger.refused.insert((base, 0, 0));
        let owner = GuestRange { base, len: 0x780000 };
        let a = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
        let b = GuestRange { base: a.base + a.len, len: a.len };
        let mut rec = NoteRecorder::default();
        let mut io = Io { arena: &Reader(2), rec: &mut rec, holes: &mut Sink };
        for r in [a, b] {
            s.memory_written(r);
            s.meta_filled(r, 0);
            s.memory_filled(&mut io, r, 0);
        }
        let first = RecordedFill {
            at: At { queue: 0, submit: 14, packet: 2635 * 4, seq: 2635 }, range: a, word: 0,
            point: FillPoint {
                start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                slot: 0, batch: 7, version: 1,
                buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: a.len },
            },
        };
        let stamp = { let e = s.active.surfaces.get(&base).unwrap(); s.layer_stamp(base, e, 0) };
        // Control: Arena homes without a recorded receipt are not a proof, bound or refused owner or not.
        assert_eq!(s.fill_cover_why(&Reader(2), base, b.base, stamp), Err("no_fills"));
        s.set_command(first.at.cmd());
        s.dispatch_fill(&mut io, a, 0, Some(0), Some(first), None);
        // The bound, refused owner does not obstruct the exact ordered clip.
        assert_eq!(s.fill_cover_why(&Reader(1), base, b.base, stamp), Ok(()));
        // Unordered receipt, and a clip that reaches bytes the receipt does not cover, stay refused.
        assert_eq!(s.fill_cover_why(&Reader(0), base, b.base, stamp), Err("unordered"));
        assert!(s.fill_cover_why(&Reader(1), base, b.base + 0x1000, stamp).is_err());
        // The whole layer still has no proof: the refusal is not suppressed.
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), Some(name::IMAGE_TWO_HOMES));
        // A true missing writer: an unknown write forgets every receipt.
        s.memory_write_unknown();
        assert_eq!(s.fill_cover_why(&Reader(1), base, b.base, stamp), Err("no_fills"));
        done(s);
    }

    /// The live gfx#5017 owner (refill of 0x10cbb00000 layer 0): the refused 1280x720 image at 0x10cc3f0000 sits in a PRT aperture, and
    /// two newer receipted zero fills (homes 0x65d, 0x660) cover its whole layer, which named `cover=Err("backing")`. Zero fills are the
    /// memory's bytes mapped or not. A non-zero word, a save hole, and an unordered receipt keep the refusal.
    #[test]
    fn fill_cover_over_prt_memory_accepts_only_ordered_zero_fills() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use ash::vk::Handle;
        use crate::gpu::native_frame::images::alias::prt_fill::{PRT_WORD, SAVE_HOLE};
        struct Prt { hole: bool, order: u64 }
        impl Arena for Prt {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { self.hole.then_some("gpu_image_contents") }
            fn prt_region(&self, _: GuestRange) -> bool { true }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.order }
        }
        let cases = [
            (0, false, 1, Ok(())),
            (0x3c3c_3c3c, false, 1, Err(PRT_WORD)),
            (0, true, 1, Err(SAVE_HOLE)),
            (0, false, 0, Err("unordered")),
        ];
        for (word_b, hole, order, want) in cases {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            let base = 0x10cc3f0000;
            let layout = layout_of(27, 71, 1280, 720, 1, 1);
            let mut e = entry(base, layout, 1, 1);
            e.width = 1280;
            e.height = 720;
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 2073));
            s.surf_insert(base, e);
            s.contents.ledger.record_levels_must(base, 0, 0, (0, 1), &Must::Nothing);
            s.contents.ledger.refused.insert((base, 0, 0));
            let a = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
            let b = GuestRange { base: a.base + a.len, len: a.len };
            let fills = [(a, 0u32), (b, word_b)];
            let ordered = Prt { hole: false, order: 1 };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena: &ordered, rec: &mut rec, holes: &mut Sink };
            for (r, word) in fills {
                s.memory_written(r);
                s.meta_filled(r, word);
                s.memory_filled(&mut io, r, word.to_le_bytes()[0]);
            }
            let stamp = { let e = s.active.surfaces.get(&base).unwrap(); s.layer_stamp(base, e, 0) };
            for (i, (r, word)) in fills.into_iter().enumerate() {
                let seq = 0x10f9 + 12 * i as u64;
                let fill = RecordedFill {
                    at: At { queue: 0, submit: 16, packet: seq * 4, seq }, range: r, word,
                    point: FillPoint {
                        start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                        slot: 0, batch: 7, version: 1,
                        buffer: BufRef { buffer: vk::Buffer::from_raw(11 + i as u64), offset: 0, len: r.len },
                    },
                };
                s.set_command(fill.at.cmd());
                s.dispatch_fill(&mut io, r, word, Some(word.to_le_bytes()[0]), Some(fill), None);
            }
            // The owner's whole layer, as `layer_verdict_with` asks: the first piece (fill a, zero) and the second (fill b).
            let query = Prt { hole, order };
            assert_eq!(s.fill_cover_why(&query, base, base + 0x780000, stamp), want, "word {word_b:#x} hole {hole} order {order}");
            done(s);
        }
    }

    /// The live arena keeps no write stamps (`QueueArena`): the layer verdict itself gives the arena a layer every byte of which receipted
    /// dispatch fills newer than the layer's write hold (the two halves over the RGBA16F owner whose bound writer never ran), a compressed
    /// surface's too, which the reader's clip route does not take. No receipt, an unordered receipt, one byte no receipt holds, and a write
    /// of unknown extent keep the refusal.
    #[test]
    fn receipted_fills_over_every_byte_give_the_live_arena_the_layer() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use ash::vk::Handle;
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        fn verdict(s: &CensusImages, arena: &dyn Arena, base: u64) -> Verdict {
            s.layer_verdict(arena, base, &s.active.surfaces[&base], 0)
        }
        let mut s = CensusImages::with_diagnostics();
        s.track_writers();
        let base = 0x10cc3f0000;
        let layout = layout_of(27, 71, 1280, 720, 1, 1);
        let mut e = entry(base, layout, 1, 1);
        (e.width, e.height) = (1280, 720);
        e.format = vk::Format::R16G16B16A16_SFLOAT;
        e.bound_writer = Some((0, 2073));
        s.surf_insert(base, e);
        s.contents.ledger.record_levels_must(base, 0, 0, (0, 1), &Must::Nothing);
        s.contents.ledger.refused.insert((base, 0, 0));
        let a = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
        let b = GuestRange { base: a.base + a.len, len: a.len };
        let make = |seq, range: GuestRange, version| RecordedFill {
            at: At { queue: 0, submit: 14, packet: seq * 4, seq }, range, word: 0,
            point: FillPoint {
                start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                slot: 0, batch: 7, version,
                buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: range.len },
            },
        };
        let two = Verdict::Refuse(name::IMAGE_TWO_HOMES);
        let mut rec = NoteRecorder::default();
        let mut io = Io { arena: &Reader(2), rec: &mut rec, holes: &mut Sink };
        // Control: Arena homes of the same writes without receipts prove nothing.
        for r in [a, b] {
            s.memory_written(r);
            s.meta_filled(r, 0);
        }
        assert_eq!(verdict(&s, &Reader(2), base), two);
        for (seq, r, version) in [(0xa4b, a, 1), (0xa57, b, 2)] {
            let f = make(seq, r, version);
            s.set_command(f.at.cmd());
            s.dispatch_fill(&mut io, r, 0, Some(0), Some(f), None);
        }
        assert_eq!(verdict(&s, &Reader(2), base), Verdict::Arena);
        // Compressed: the clip route is off, the whole-layer cover is not.
        s.active.surfaces.get_mut(&base).unwrap().dcc = true;
        assert_eq!(verdict(&s, &Reader(2), base), Verdict::Arena);
        // A reader not ordered after the second fill.
        assert_eq!(verdict(&s, &Reader(1), base), two);
        s.active.surfaces.get_mut(&base).unwrap().dcc = false;
        // One byte of the layer a write with no receipt holds.
        let end = base + 0x780000;
        s.memory_written(GuestRange { base: end - 1, len: 1 });
        assert_eq!(verdict(&s, &Reader(2), base), two);
        // A write of unknown extent forgets every receipt.
        s.memory_write_unknown();
        assert_eq!(verdict(&s, &Reader(2), base), two);
        done(s);
    }

    /// pm11ii gfx#6271: the compressed RGBA16F owner 0x10cc3f0000 (bound writer never ran, cell refused) meets a reader of the array
    /// cell 0x10cbb00000. Only the first of the two receipted dispatch fills is known. The reader's clip is exactly that fill's bytes, so
    /// it is the arena's for a compressed owner as for a plain one. The rest of the layer has no receipt and keeps the refusal, an
    /// unordered receipt grants nothing, and a clip that leaves the receipt stays refused.
    #[test]
    fn a_compressed_refused_owner_gives_a_receipted_clip_and_keeps_the_rest_refused() {
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use ash::vk::Handle;
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        for dcc in [false, true] {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            let base = 0x10cc3f0000;
            let layout = layout_of(27, 71, 1280, 720, 1, 1);
            let mut e = entry(base, layout, 1, 1);
            (e.width, e.height) = (1280, 720);
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 2073));
            e.dcc = dcc;
            s.surf_insert(base, e);
            s.contents.ledger.record_levels_must(base, 0, 0, (0, 1), &Must::Nothing);
            s.contents.ledger.refused.insert((base, 0, 0));
            let owner = GuestRange { base, len: 0x780000 };
            let a = GuestRange { base: 0x10cbb00000, len: 0xf00000 };
            let b = GuestRange { base: a.base + a.len, len: a.len };
            let left = GuestRange { base, len: b.base - base };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena: &Reader(2), rec: &mut rec, holes: &mut Sink };
            for r in [a, b] {
                s.memory_written(r);
                s.meta_filled(r, 0);
                s.memory_filled(&mut io, r, 0);
            }
            let refusal = Some(name::IMAGE_TWO_HOMES);
            // Control: Arena homes with no receipt prove nothing, compressed or not.
            assert_eq!(s.guest_sync_refusal_of(&Reader(2), left), refusal, "dcc {dcc}");
            let first = RecordedFill {
                at: At { queue: 0, submit: 14, packet: 2635 * 4, seq: 2635 }, range: a, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: a.len },
                },
            };
            s.set_command(first.at.cmd());
            s.dispatch_fill(&mut io, a, 0, Some(0), Some(first), None);
            assert_eq!(s.guest_sync_refusal_of(&Reader(1), left), None, "dcc {dcc}");
            assert_eq!(s.guest_sync_refusal_of(&Reader(1), a), None, "dcc {dcc}");
            assert!(s.guest_sync_layers::<true>(&Reader(1), left, None).unwrap().is_empty(), "dcc {dcc}: nothing is exported");
            // The unreceipted rest of the layer, a clip leaving the receipt, and an unordered receipt keep the refusal.
            assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "dcc {dcc}");
            assert_eq!(s.guest_sync_refusal_of(&Reader(1), GuestRange { len: left.len + 1, ..left }), refusal, "dcc {dcc}");
            assert_eq!(s.guest_sync_refusal_of(&Reader(0), left), refusal, "dcc {dcc}");
            // A write of unknown extent forgets the receipt.
            s.memory_write_unknown();
            assert_eq!(s.guest_sync_refusal_of(&Reader(1), left), refusal, "dcc {dcc}");
            done(s);
        }
    }

    #[test]
    fn intact_arena_clear_needs_every_layer_and_an_idle_known_writer_set() {
        struct LiveFill(Option<Vec<(u64, u64)>>);
        impl Arena for LiveFill {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn device_wrote(&self, _: GuestRange) -> bool { true }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { self.0.clone() }
        }
        let layout = layout_of(27, 56, 64, 64, 1, 4);
        let ss = layout.slice_size;
        let all = GuestRange { base: BASE, len: 4 * ss };
        let end = BASE + all.len;
        let mut s = CensusImages::with_diagnostics();
        s.contents.ledger.track = true;
        s.homes_memory_written(all);
        s.fills_add(BASE, end, 0);
        s.surf_insert(BASE, entry(BASE, layout, 1, 4));
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 4));
        let idle = LiveFill(Some(Vec::new()));
        let clip = GuestRange { base: BASE, len: 16 };
        let refusal = Some(name::IMAGE_TWO_HOMES);
        assert_eq!(s.guest_sync_refusal_of(&LiveFill(None), clip), refusal);
        assert_eq!(s.guest_sync_refusal_of(&LiveFill(Some(vec![(end - 1, end)])), clip), refusal);
        assert_eq!(s.guest_sync_refusal_of(&idle, clip), None);
        assert!(s.guest_sync_layers::<true>(&idle, all, None).unwrap().is_empty());
        s.contents.ledger.refused.insert((BASE, 0, 3));
        assert_eq!(s.guest_sync_refusal_of(&idle, clip), refusal);
        s.contents.ledger.refused.remove(&(BASE, 0, 3));
        s.fills_subtract(end - 1, end);
        assert_eq!(s.guest_sync_refusal_of(&idle, clip), refusal);
        s.fills_add(end - 1, end, 0);
        assert_eq!(s.guest_sync_refusal_of(&idle, clip), None);
        s.homes_memory_written(GuestRange { base: end - 1, len: 1 });
        assert_eq!(s.guest_sync_refusal_of(&idle, clip), refusal);
        done(s);
    }

    #[test]
    fn layer_clear_mirror_keeps_distinct_ordered_origins_for_equal_fills() {
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        let base = 0x10cbb00000;
        let layout = layout_of(27, 20, 2560, 1440, 1, 4);
        let stride = layout.slice_size;
        let mut s = CensusImages::with_diagnostics();
        s.track_writers();
        let mut rec = NoteRecorder::default();
        let mut io = Io { arena: &Reader(4), rec: &mut rec, holes: &mut Sink };
        for i in 0..4u64 {
            let range = GuestRange { base: base + i * stride, len: stride };
            let fill = RecordedFill {
                at: At { queue: 0, submit: 8, packet: 4 + i * 4, seq: i + 1 }, range, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: i + 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: i * stride, len: stride },
                },
            };
            s.set_command(fill.at.cmd());
            s.dispatch_fill(&mut io, range, 0, Some(0), Some(fill), None);
        }
        let end = base + 4 * stride;
        assert_eq!(s.fill_over(base, end), Some(0));
        assert_eq!(s.contents.ledger.homes.single_arena_stamp(base, end), None);
        let mut e = entry(base, layout, 1, 4);
        e.image = vk::Image::from_raw(12);
        e.format = vk::Format::R32_UINT;
        (e.width, e.height) = (2560, 1440);
        s.surf_insert(base, e);
        s.contents.ledger.record_levels(base, 0, 0, (0, 4));
        let first = GuestRange { base, len: 0x170000 };
        let both = GuestRange { base: base + stride - 4, len: 8 };
        let second = GuestRange { base: base + stride, len: 4 };
        let refused = Some(name::IMAGE_TWO_HOMES);
        assert_eq!(s.guest_sync_refusal_of(&Reader(4), first), refused);
        s.remember_created_arena_mirror(&Reader(1), base, 0);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), first), None);
        assert_eq!(s.guest_sync_refusal_of(&Reader(4), second), refused, "creation did not order the second fill");
        s.remember_created_arena_mirror(&Reader(4), base, 0);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), both), refused, "a reader must order both layers");
        assert_eq!(s.guest_sync_refusal_of(&Reader(2), both), None);
        s.contents.ledger.record_levels(base, 0, 0, (1, 1));
        assert_eq!(s.guest_sync_refusal_of(&Reader(4), second), refused, "a later layer write breaks its origin");
        assert_eq!(s.guest_sync_refusal_of(&Reader(4), first), None);
        assert!(rec.0.is_empty());
        let removed = s.surf_remove(&base).unwrap();
        assert!(s.guest_reads.homes.lock().mirrors.is_empty());
        s.surf_insert(base, removed);
        assert_eq!(s.guest_sync_refusal_of(&Reader(4), first), refused);
        done(s);
    }

    #[test]
    fn creation_clear_mirror_serves_only_the_current_ordered_fill_clip() {
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};

        struct Reader(bool);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, _: RecordedFill, _: GuestRange) -> bool { self.0 }
        }

        let base = 0x10cbb00000;
        let layout = layout_of(27, 20, 2560, 1440, 1, 4);
        let stride = layout.slice_size;
        assert_eq!(stride, 0xf00000);
        let range = GuestRange { base, len: 4 * stride };
        let clip = GuestRange { base, len: 0x170000 };
        let mut s = CensusImages::with_diagnostics();
        s.track_writers();
        let ordered = Reader(true);
        let at = At { queue: 0, submit: 8, packet: 4, seq: 1 };
        let empty = Some(name::IMAGE_TWO_HOMES);
        let mut rec = NoteRecorder::default();
        let mut io = Io { arena: &ordered, rec: &mut rec, holes: &mut Sink };
        let fill = RecordedFill {
            at, range, word: 0,
            point: FillPoint {
                start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                slot: 0, batch: 1, version: 1,
                buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: range.len },
            },
        };
        s.set_command(at.cmd());
        s.dispatch_fill(&mut io, range, 0, Some(0), Some(fill), None);
        let mut e = entry(base, layout, 1, 4);
        e.image = vk::Image::from_raw(12);
        e.format = vk::Format::R32_UINT;
        (e.width, e.height) = (2560, 1440);
        s.surf_insert(base, e);
        s.contents.ledger.record_levels(base, 0, 0, (0, 4));

        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), empty, "the older receipt alone cannot replace an image");
        s.remember_created_arena_mirror(&ordered, base, 1);
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), empty, "a different fill word does not prove the clear");
        s.remember_created_arena_mirror(&Reader(false), base, 0);
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), empty, "creation must have observed the fill in order");
        s.remember_created_arena_mirror(&ordered, base, 0);
        assert_eq!(s.guest_sync_refusal_of(&Reader(false), clip), empty, "another queue still needs to order the fill");
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), None);
        assert!(s.guest_sync_layers::<true>(&ordered, clip, None).unwrap().is_empty());

        let missed = GuestRange { base: base + clip.len, len: 1 };
        s.skipped_wrote(missed, true, &[(missed.base, missed.base + 1)]);
        assert_eq!(s.guest_sync_refusal_of(&ordered, GuestRange { len: clip.len + 1, ..clip }), empty);
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), None, "the neighbouring unknown byte is outside the read");
        s.contents.ledger.refused.insert((base, 0, 0));
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), empty, "a refused image cell grants no origin");
        s.contents.ledger.refused.remove(&(base, 0, 0));
        s.contents.ledger.record_levels(base, 0, 0, (0, 1));
        assert_eq!(s.guest_sync_refusal_of(&ordered, clip), empty, "a subsequent image write invalidates the mirror");
        assert!(rec.0.is_empty());
        done(s);
    }

    /// pm11ni q48#92 (L1918 to L1920): gfx#1998 drew the RGBA16F owner 0x10c97b0000, then the receipted dispatch fill gfx#2102 covered
    /// it (Arena home 0x35e) and cleared the image to the same bytes (image stamp 0x35f): `cover=Err("older_than_image")`. The clear's
    /// ordered origin leaves the layer the arena's, nothing exported. Another producer, another byte, a fill unordered when cleared or
    /// for the reader, a later byte or image write, and a fill over part of the layer keep `image_two_homes`.
    #[test]
    fn a_derived_fill_clear_of_a_drawn_image_leaves_the_ordered_fill_the_newest_home() {
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use crate::gpu::native_frame::images::ledger::ColorStore;
        struct Reader(u64);
        impl Arena for Reader {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        const CLEAR: u64 = 0x51;
        let base = 0x10c97b0000;
        let owner = GuestRange { base, len: 0x780000 };
        let end = base + owner.len;
        let refusal = Some(name::IMAGE_TWO_HOMES);
        // The drawn owner, the fill over `fill`, then the clear `memory_filled` records (its rows and producer: no device here).
        let rig = |fill: GuestRange| {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            let mut e = entry(base, layout_of(27, 71, 1280, 720, 1, 1), 1, 1);
            e.image = vk::Image::from_raw(13);
            (e.width, e.height) = (1280, 720);
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 1998));
            assert_eq!(e.range, Some((base, owner.len)));
            s.surf_insert(base, e);
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            let f = RecordedFill {
                at: At { queue: 0, submit: 8, packet: 2102 * 4, seq: 2102 }, range: fill, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: fill.len },
                },
            };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena: &Reader(1), rec: &mut rec, holes: &mut Sink };
            s.set_command(f.at.cmd());
            s.dispatch_fill(&mut io, fill, 0, Some(0), Some(f), None);
            let stamp = s.contents.ledger.homes.single_arena_stamp(fill.base, fill.base + fill.len).unwrap();
            if fill == owner {
                assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), None, "a fill newer than the draw alone is the arena's");
            }
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            s.contents.ledger.color_producer(base, (0, 0), (0, 1), ColorStore::Transfer { recording: CLEAR });
            (s, stamp)
        };

        let (mut s, stamp) = rig(owner);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "the live order: the clear is stamped after the fill");
        s.remember_filled_arena_mirrors(&Reader(1), owner, 0, stamp, CLEAR + 1);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "a producer other than the fill's clear");
        s.remember_filled_arena_mirrors(&Reader(1), owner, 0x3c, stamp, CLEAR);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "a byte other than the fill's");
        s.remember_filled_arena_mirrors(&Reader(0), owner, 0, stamp, CLEAR);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "the fill was not ordered when the clear was recorded");
        s.remember_filled_arena_mirrors(&Reader(1), owner, 0, stamp, CLEAR);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), None);
        assert!(s.guest_sync_layers::<true>(&Reader(1), owner, None).unwrap().is_empty(), "the arena holds the bytes: nothing exported");
        assert_eq!(s.guest_sync_refusal_of(&Reader(0), owner), refusal, "a reader not ordered after the fill");
        s.memory_written(GuestRange { base: end - 1, len: 1 });
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "a later byte write without a receipt");
        done(s);

        let (mut s, stamp) = rig(owner);
        s.remember_filled_arena_mirrors(&Reader(1), owner, 0, stamp, CLEAR);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), None);
        s.contents.ledger.record_levels(base, 0, 0, (0, 1));
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "a later image write");
        done(s);

        let half = GuestRange { base, len: owner.len / 2 };
        let (mut s, stamp) = rig(half);
        s.remember_filled_arena_mirrors(&Reader(1), half, 0, stamp, CLEAR);
        assert_eq!(s.guest_sync_refusal_of(&Reader(1), owner), refusal, "a fill of half the layer proves no whole cell");
        done(s);
    }

    /// pm11wi gfx#4744 (L2213 to L2231): the RGBA16F owner 0x10cbc70000 inside layer 0 of the R32 array 0x10cbb00000 was cleared (image stamp
    /// 0x66e) by the same dispatch that filled the layer (Arena home 0x66d): `cover=Err("older_than_image")`. With the live arena's pending
    /// writes of a known reach the homes table alone would make the clear the layer's newest bytes and owe a write-back of an image that holds
    /// only what the arena holds. The clear's mirror proves the equal bytes, so the layer is the arena's and nothing is exported. A later
    /// image write, a later unreceipted buffer write, a producer other than the clear, another fill byte and a fill the reader is not
    /// ordered after each leave the layer not the arena's, and the first failed predicate is named.
    #[test]
    fn a_receipted_fills_clear_proves_the_layer_the_arenas_where_the_homes_table_would_owe_the_image() {
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use crate::gpu::native_frame::images::ledger::ColorStore;
        /// The live arena's view: no write stamps, pending writes of a known (empty) reach.
        struct Live(u64);
        impl Arena for Live {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { Some(Vec::new()) }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        const CLEAR: u64 = 0x51;
        let base = 0x10cbc70000;
        let owner = GuestRange { base, len: 0x780000 };
        let end = base + owner.len;
        let rig = || {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            s.retirement.live_retire = true;
            let mut e = entry(base, layout_of(27, 71, 1280, 720, 1, 1), 1, 1);
            e.image = vk::Image::from_raw(13);
            (e.width, e.height) = (1280, 720);
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 4345));
            s.surf_insert(base, e);
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            let f = RecordedFill {
                at: At { queue: 0, submit: 8, packet: 4345 * 4, seq: 4345 }, range: owner, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: owner.len },
                },
            };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena: &Live(1), rec: &mut rec, holes: &mut Sink };
            s.set_command(f.at.cmd());
            s.dispatch_fill(&mut io, owner, 0, Some(0), Some(f), None);
            let stamp = s.contents.ledger.homes.single_arena_stamp(base, end).unwrap();
            // The clear `memory_filled` records, stamped after the fill (its rows and producer: no device here).
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            s.contents.ledger.color_producer(base, (0, 0), (0, 1), ColorStore::Transfer { recording: CLEAR });
            (s, stamp)
        };
        let verdict = |s: &CensusImages, arena: &Live| s.layer_verdict(arena, base, &s.active.surfaces[&base], 0);
        let why = |s: &CensusImages, arena: &Live| {
            let stamp = s.layer_stamp(base, &s.active.surfaces[&base], 0);
            s.arena_mirror_why(arena, base, &s.active.surfaces[&base], 0, (base, end), (base, end), stamp)
        };

        let (mut s, stamp) = rig();
        assert_ne!(verdict(&s, &Live(1)), Verdict::Arena, "the older receipt alone cannot replace the newer image");
        assert_eq!(why(&s, &Live(1)), Err("no_mirror"));
        // Nothing is kept for another byte, another producer, or a fill the clear was not ordered after.
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0x3c, Some((stamp, CLEAR))), Err("fill_word"));
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR + 1))), Err("other_producer"));
        assert_eq!(s.remember_arena_mirror_why(&Live(0), base, 0, Some((stamp, CLEAR))), Err("unordered"));
        assert_ne!(verdict(&s, &Live(1)), Verdict::Arena);
        // Positive: the clear's own mirror proves the bytes equal and ordered; the layer is the arena's and nothing is exported.
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(why(&s, &Live(1)), Ok(()));
        assert_eq!(verdict(&s, &Live(1)), Verdict::Arena);
        assert!(s.guest_sync_layers::<true>(&Live(1), owner, None).unwrap().is_empty());
        // A reader not ordered after the fill has no proof.
        assert_eq!(why(&s, &Live(0)), Err("unordered"));
        assert_ne!(verdict(&s, &Live(0)), Verdict::Arena);
        // Negative: a later unreceipted buffer write over the layer ends the proof.
        s.memory_written(GuestRange { base: end - 1, len: 1 });
        assert_ne!(verdict(&s, &Live(1)), Verdict::Arena, "a later buffer write");
        done(s);

        // Negative: a later image write is a newer stamp the mirror was not made for.
        let (mut s, stamp) = rig();
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(verdict(&s, &Live(1)), Verdict::Arena);
        s.contents.ledger.record_levels(base, 0, 0, (0, 1));
        assert_eq!(why(&s, &Live(1)), Err("no_mirror"));
        assert_ne!(verdict(&s, &Live(1)), Verdict::Arena, "a later image write");
        done(s);

        // Negative: another producer of the cell after the clear.
        let (mut s, stamp) = rig();
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        s.contents.ledger.color_producer(base, (0, 0), (0, 1), ColorStore::Transfer { recording: CLEAR + 1 });
        assert_eq!(why(&s, &Live(1)), Err("other_producer"));
        assert_ne!(verdict(&s, &Live(1)), Verdict::Arena, "a producer other than the clear");
        done(s);

        // A device-valued owner is no one plain run of the memory: the proof is not tried and the bar is named.
        let (mut s, stamp) = rig();
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        s.active.surfaces.get_mut(&base).unwrap().device_value = vec![(0, 1)];
        assert_eq!(s.cover_barred(base, &s.active.surfaces[&base]), Some("device_value"));
        done(s);
    }

    /// `Entry::device_value` names exact layers: the bar on the fill and mirror proofs is the consumed layer's, not the image's. A layer outside
    /// the runs is proven by the clear's mirror as before (positive); a layer inside them, a sparse, dense or unbound owner stays barred, and a
    /// later buffer write still ends the proof of the unbarred layer (negatives).
    #[test]
    fn the_device_value_bar_is_the_consumed_layers_only() {
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use crate::gpu::native_frame::images::ledger::ColorStore;
        struct Live(u64);
        impl Arena for Live {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { Some(Vec::new()) }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= self.0 }
        }
        const CLEAR: u64 = 0x51;
        let base = 0x10cbc70000;
        let owner = GuestRange { base, len: 0x780000 };
        let end = base + owner.len;
        let rig = |runs: Vec<(u32, u32)>| {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            s.retirement.live_retire = true;
            let mut e = entry(base, layout_of(27, 71, 1280, 720, 1, 1), 1, 1);
            e.image = vk::Image::from_raw(13);
            (e.width, e.height) = (1280, 720);
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 4345));
            e.device_value = runs;
            s.surf_insert(base, e);
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            let f = RecordedFill {
                at: At { queue: 0, submit: 8, packet: 4345 * 4, seq: 4345 }, range: owner, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: owner.len },
                },
            };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena: &Live(1), rec: &mut rec, holes: &mut Sink };
            s.set_command(f.at.cmd());
            s.dispatch_fill(&mut io, owner, 0, Some(0), Some(f), None);
            let stamp = s.contents.ledger.homes.single_arena_stamp(base, end).unwrap();
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            s.contents.ledger.color_producer(base, (0, 0), (0, 1), ColorStore::Transfer { recording: CLEAR });
            (s, stamp)
        };
        let verdict = |s: &CensusImages| s.layer_verdict(&Live(1), base, &s.active.surfaces[&base], 0);

        // Positive: the device runs name another layer, so layer 0 is a plain run of memory and the clear's mirror proves it the arena's.
        let (mut s, stamp) = rig(vec![(1, 2)]);
        assert_eq!(s.cover_barred(base, &s.active.surfaces[&base]), Some("device_value"));
        assert_eq!(s.cover_barred_layer(base, &s.active.surfaces[&base], 0), None);
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(verdict(&s), Verdict::Arena);
        assert!(s.guest_sync_layers::<true>(&Live(1), owner, None).unwrap().is_empty());
        // Negative: a later buffer write over the unbarred layer still ends the proof.
        s.memory_written(GuestRange { base: end - 1, len: 1 });
        assert_ne!(verdict(&s), Verdict::Arena, "a later buffer write");
        done(s);

        // Negative: the layer is inside a device run, so it holds the device's value and the proof is not tried.
        let (mut s, stamp) = rig(vec![(0, 1)]);
        assert_eq!(s.cover_barred_layer(base, &s.active.surfaces[&base], 0), Some("device_value"));
        assert_eq!(s.remember_arena_mirror_why(&Live(1), base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_ne!(verdict(&s), Verdict::Arena, "a device-valued layer");
        done(s);

        // Negative: an unbound owner stays barred whatever the device runs name.
        let (s, _) = rig(vec![(1, 2)]);
        assert_eq!(s.cover_barred_layer(0x7e00_0000_0000, &s.active.surfaces[&base], 0), Some("unbound_base"));
        done(s);
    }

    /// pm11zi L1991 (`mirror_refused why=sparse`) and L2253 (`fill_cover_bypass why=sparse`): a sparse or dense owner whose whole layer cell is bound
    /// and mapped now takes the same receipted mirror as a plain one, and the proof is judged again at acceptance. Positive: a mapped dense cell
    /// is kept and served as the arena's with nothing exported. Negatives: a new map generation, an unmapped cell, a pending map, a missing byte
    /// or layer, no map generation, a plain owner claiming a mapping, an owner turned plain, and a later buffer write each refuse it.
    #[test]
    fn a_mapped_sparse_or_dense_cell_takes_the_receipted_mirror_only_while_mapped() {
        use crate::gpu::native_frame::images::sparse::{MapEvent, dense::Dense, host::PendingMaps};
        use ash::vk::Handle;
        use issue::seam::{FillPoint, FillStart, RecordedFill};
        use crate::gpu::native_frame::images::ledger::ColorStore;
        struct Live { epoch: std::cell::Cell<Option<u64>>, unmapped: std::cell::Cell<bool> }
        impl Arena for Live {
            fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { panic!("no transfer") }
            fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> { panic!("no host read") }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { Some(Vec::new()) }
            fn ordered_fill(&self, f: RecordedFill, _: GuestRange) -> bool { f.point.version <= 1 }
            fn clip_epoch(&self) -> Option<(u64, u64, u64)> { self.epoch.get().map(|g| (1, g, 0)) }
            fn non_resident(&self, _: GuestRange) -> bool { self.unmapped.get() }
        }
        const CLEAR: u64 = 0x51;
        let base = 0x10cbc70000;
        let owner = GuestRange { base, len: 0x780000 };
        let end = base + owner.len;
        let live = || Live { epoch: std::cell::Cell::new(Some(7)), unmapped: std::cell::Cell::new(false) };
        let rig = |arena: &Live, dense: bool, pending: &Arc<PendingMaps>| {
            let mut s = CensusImages::with_diagnostics();
            s.track_writers();
            s.retirement.live_retire = true;
            let mut e = entry(base, layout_of(27, 71, 1280, 720, 1, 1), 1, 1);
            e.image = vk::Image::from_raw(13);
            (e.width, e.height) = (1280, 720);
            e.format = vk::Format::R16G16B16A16_SFLOAT;
            e.bound_writer = Some((0, 4345));
            if dense {
                let slice = e.slice.unwrap();
                e.dense = Some(Dense {
                    fallback: "test_dense_image", base, slice, layers: 1, lo: 0, hi: slice,
                    view: None, mips: 0..1, spans: Vec::new(), depth_runs: None,
                });
            }
            s.sparse.pending = Some(pending.clone());
            s.surf_insert(base, e);
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            let f = RecordedFill {
                at: At { queue: 0, submit: 8, packet: 4345 * 4, seq: 4345 }, range: owner, word: 0,
                point: FillPoint {
                    start: FillStart { before: issue::arena::write_stamp(), map: 1, events: 0, memory: 0 },
                    slot: 0, batch: 7, version: 1,
                    buffer: BufRef { buffer: vk::Buffer::from_raw(11), offset: 0, len: owner.len },
                },
            };
            let mut rec = NoteRecorder::default();
            let mut io = Io { arena, rec: &mut rec, holes: &mut Sink };
            s.set_command(f.at.cmd());
            s.dispatch_fill(&mut io, owner, 0, Some(0), Some(f), None);
            let stamp = s.contents.ledger.homes.single_arena_stamp(base, end).unwrap();
            s.contents.ledger.record_levels(base, 0, 0, (0, 1));
            s.contents.ledger.color_producer(base, (0, 0), (0, 1), ColorStore::Transfer { recording: CLEAR });
            (s, stamp)
        };
        let verdict = |s: &CensusImages, a: &Live| s.layer_verdict(a, base, &s.active.surfaces[&base], 0);
        let why = |s: &CensusImages, a: &Live| {
            let stamp = s.layer_stamp(base, &s.active.surfaces[&base], 0);
            s.arena_mirror_why(a, base, &s.active.surfaces[&base], 0, (base, end), (base, end), stamp)
        };

        // Positive: bound and mapped, so the clear's mirror is kept and the layer is the arena's.
        let (arena, pending) = (live(), Arc::new(PendingMaps::default()));
        let (mut s, stamp) = rig(&arena, true, &pending);
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), None);
        assert_eq!(s.cover_barred_layer(base, &s.active.surfaces[&base], 0), Some("dense"), "the whole-owner bar is unchanged");
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "no mirror yet");
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(why(&s, &arena), Ok(()));
        assert_eq!(verdict(&s, &arena), Verdict::Arena);
        assert!(s.guest_sync_layers::<true>(&arena, owner, None).unwrap().is_empty());
        // Negative: a new map generation is a new proof.
        arena.epoch.set(Some(8));
        assert_eq!(why(&s, &arena), Err("cell_epoch"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "a new map generation");
        // Negative: no map generation at all (a replay arena) proves nothing.
        arena.epoch.set(None);
        assert_eq!(why(&s, &arena), Err("cell_epoch"));
        arena.epoch.set(Some(7));
        assert_eq!(why(&s, &arena), Ok(()));
        // Negative: the cell is no longer mapped.
        arena.unmapped.set(true);
        assert_eq!(why(&s, &arena), Err("cell_mapping"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "an unmapped cell");
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), Some("dense"));
        arena.unmapped.set(false);
        // Negative: a map update is pending.
        pending.push(vec![MapEvent { map_gen: 1, start: base, end: base + 1 }], Vec::new());
        assert_eq!(why(&s, &arena), Err("cell_unbound"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "a pending map");
        let _ = pending.take();
        assert_eq!(why(&s, &arena), Ok(()));
        // Negative: a layer the image does not have, or a span that is not the cell.
        let e = &s.active.surfaces[&base];
        assert_eq!(s.mapped_cell_epoch(&arena, e, base, 1, GuestRange { base: end, len: owner.len }, None), Err("cell_unbound"));
        assert_eq!(s.mapped_cell_epoch(&arena, e, base, 0, GuestRange { base, len: owner.len - 1 }, None), Err("cell_unbound"));
        // Negative: a plain owner claims no mapping, and a mirror made for a mapped owner is not the plain one's.
        s.active.surfaces.get_mut(&base).unwrap().dense = None;
        assert_eq!(s.mapped_cell_epoch(&arena, &s.active.surfaces[&base], base, 0, owner, Some(7)), Err("cell_unbound"));
        assert_eq!(why(&s, &arena), Err("mapping_changed"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "an owner turned plain");
        done(s);

        // A fill spanning the array still supplies the resident sibling when
        // its other layer has an alias debt.
        let (mut s, _) = rig(&arena, true, &pending);
        let whole = GuestRange { base, len: 2 * owner.len };
        let e = s.active.surfaces.get_mut(&base).unwrap();
        e.layers = 2;
        e.range = Some((base, whole.len));
        e.dense.as_mut().unwrap().layers = 2;
        e.layout = Ok(layout_of(27, 71, 1280, 720, 1, 2));
        e.alias_holes = alias::AliasHoles::of([(0, 1)]);
        s.guest_reads.surf_epoch += 1;
        publish_fixture_fill(&mut s, whole, 1, 0);
        let stamp = s.contents.ledger.homes.single_arena_stamp(base, base + whole.len).unwrap();
        s.contents.ledger.record_levels(base, 0, 0, (0, 2));
        s.contents.ledger.color_producer(base, (0, 0), (0, 2), ColorStore::Transfer { recording: CLEAR });
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Err("alias_holes"));
        assert_eq!(why(&s, &arena), Ok(()));
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 1), Some("dense"));
        assert!(!s.guest_reads.homes.lock().mirrors.contains_key(&(base, 1)));
        done(s);

        // Negative: a later buffer write (an alias write over the cell) is a newer home than the fill, whatever the mapping says.
        let (mut s, stamp) = rig(&arena, true, &pending);
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(verdict(&s, &arena), Verdict::Arena);
        s.memory_written(GuestRange { base: end - 1, len: 1 });
        assert_eq!(why(&s, &arena), Err("newer_or_other_home"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "an alias write");
        done(s);

        // Negative: a byte the dense image lacks, or an unmapped cell at creation, keeps no origin and names why.
        let (mut s, stamp) = rig(&arena, true, &pending);
        let slice = s.active.surfaces[&base].slice.unwrap();
        s.active.surfaces.get_mut(&base).unwrap().dense.as_mut().unwrap().spans.push((base, base + 1));
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Err("cell_unbound"));
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), Some("dense"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "a missing byte");
        s.active.surfaces.get_mut(&base).unwrap().dense.as_mut().unwrap().spans.clear();
        arena.unmapped.set(true);
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Err("cell_mapping"));
        arena.unmapped.set(false);
        assert_eq!(slice, owner.len);
        // A device-valued layer holds the device's value, not memory.
        s.active.surfaces.get_mut(&base).unwrap().device_value = vec![(0, 1)];
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Err("cell_unbound"));
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), Some("dense"));
        done(s);

        // Alias holes are layer-local: a mark on another layer leaves this mapped cell its receipted mirror, a mark on this layer refuses
        // only this layer (at creation, at acceptance and in the bar), and clearing the mark restores nothing by itself.
        use crate::gpu::native_frame::images::alias::AliasHoles;
        let (mut s, stamp) = rig(&arena, true, &pending);
        s.active.surfaces.get_mut(&base).unwrap().alias_holes = AliasHoles::of([(0, 5)]);
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), None, "a hole on layer 5 is not layer 0's");
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(why(&s, &arena), Ok(()));
        assert_eq!(verdict(&s, &arena), Verdict::Arena);
        s.active.surfaces.get_mut(&base).unwrap().alias_holes = AliasHoles::of([(0, 0)]);
        assert_eq!(why(&s, &arena), Err("alias_holes"));
        assert_eq!(s.cover_barred_live(&arena, base, &s.active.surfaces[&base], 0), Some("dense"));
        assert_ne!(verdict(&s, &arena), Verdict::Arena, "a hole on this layer");
        done(s);
        let (mut s, stamp) = rig(&arena, true, &pending);
        s.active.surfaces.get_mut(&base).unwrap().alias_holes = AliasHoles::of([(0, 0)]);
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Err("alias_holes"));
        done(s);

        // A plain owner is judged as before.
        let (mut s, stamp) = rig(&arena, false, &pending);
        assert_eq!(s.remember_arena_mirror_why(&arena, base, 0, Some((stamp, CLEAR))), Ok(()));
        assert_eq!(verdict(&s, &arena), Verdict::Arena);
        done(s);
    }

    /// `homes_newer_pieces` takes the live arena's pending write pieces only as a known-reach guard (they carry no stamps): the order is the
    /// homes table's. A pending write over a home older than the layer's write changes nothing (the write-back is recorded after it), one over
    /// a newer Arena home is cut around as that home, one over a newer foreign home refuses, and a pending write of unknown reach refuses.
    #[test]
    fn pending_arena_writes_never_stand_in_for_the_homes_tables_order() {
        use crate::gpu::native_frame::images::ledger::homes::Home;
        struct Pending(Stamped, Option<Vec<(u64, u64)>>);
        impl Arena for Pending {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.0.run.locate(r) }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.0.run.read(r, out) }
            fn save_hole(&self, r: GuestRange) -> Option<&str> { self.0.run.save_hole(r) }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { self.1.clone() }
        }
        let (mut s, a, ss) = store(|_| {});
        s.track_writers();
        s.retirement.live_retire = true;
        let layer = GuestRange { base: BASE, len: ss };
        let whole = vec![(BASE, BASE + ss)];
        let arena = Pending(a, Some(whole.clone()));
        let unknown = Pending(Stamped::new(BASE, 4 * ss as usize, Vec::new()), None);
        let fill = issue::arena::write_stamp();
        s.contents.ledger.homes.put(BASE, BASE + ss, Home::Arena, fill);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let stamp = s.layer_stamp(BASE, &s.active.surfaces[&BASE], 0);
        assert!(stamp > fill);
        // Positive: the pending fill under the image's write is older, so no newer part.
        assert_eq!(s.homes_newer_pieces(&arena, BASE, layer, stamp), Some(vec![]));
        // Negative: pending writes of unknown reach give no order.
        assert_eq!(s.homes_newer_pieces(&unknown, BASE, layer, stamp), None);
        // A newer Arena home is the part cut around, whatever the pending reach reports.
        let half = (BASE, BASE + ss / 2);
        s.contents.ledger.homes.put(half.0, half.1, Home::Arena, issue::arena::write_stamp());
        assert_eq!(s.homes_newer_pieces(&arena, BASE, layer, stamp), Some(vec![half]));
        assert_eq!(s.homes_newer_pieces(&Pending(Stamped::new(BASE, 4 * ss as usize, Vec::new()), Some(Vec::new())), BASE, layer, stamp), Some(vec![half]));
        // Negative: a newer foreign home over the pending bytes refuses.
        s.contents.ledger.homes.put(half.0, half.1, Home::Cell { base: BASE + 0x40_0000, level: 0, layer: 0 }, issue::arena::write_stamp());
        assert_eq!(s.homes_newer_pieces(&arena, BASE, layer, stamp), None);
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
        assert_eq!(s.first_owed(&a, BASE, GuestRange { base: BASE + ss + 8, len: 8 }, None), Some((1, Verdict::Image)));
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

    /// pm11si first q48#92: a parked image restored after its read wrote the held image's range and its own tail back to the arena owes those
    /// cells the arena's bytes whole (`owe_held_tail`, `refill_mark_cells`). Its own copy is older at every byte there, so the layer sync gives
    /// the arena's and never writes the image back over the newest words. A layer owed in part, a served cell, a refused or skipped writer,
    /// another frame or a recorded write since keeps the image's own verdict (negatives).
    #[test]
    fn a_layer_owed_whole_from_the_arena_is_never_written_back_over_it() {
        use std::collections::BTreeSet as Set;
        let (mut s, a, ss) = store(|e| e.native_made = true);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let layer1 = GuestRange { base: BASE + ss, len: ss };
        // Negative control: nothing owed, the image's copy is the newest and its layer is written back.
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert!(s.guest_sync_owed_of(&a, layer1));
        // Positive: every level of layer 1 owed the arena's bytes whole: the arena's, no sync owed, nothing refused; layer 0 is still the image's.
        let whole: Set<(u32, u32)> = (0..3).map(|l| (l, 1)).collect();
        s.refill_mark_cells(BASE, &whole);
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image, Verdict::Arena]);
        assert!(!s.guest_sync_owed_of(&a, layer1));
        assert_eq!(s.guest_sync_refusal_of(&a, layer1), None);
        // A layer owed in part (two of its three levels): the image's level 2 bytes are still the newest, the layer is the image's.
        s.refill_mark_cells(BASE, &Set::from([(0, 0), (1, 0)]));
        assert_eq!(verdicts(&s, &a, ss)[0], Verdict::Image);
        // A served cell no longer pins the layer; owed again, it does.
        s.refills.refill.stale.get_mut(&BASE).expect("record").cells.remove(&(2, 1));
        assert_eq!(verdicts(&s, &a, ss)[1], Verdict::Image);
        s.refill_mark_cells(BASE, &whole);
        assert_eq!(verdicts(&s, &a, ss)[1], Verdict::Arena);
        // A refused writer of the layer since: not the arena's by the debt.
        s.contents.ledger.refused.insert((BASE, 1, 1));
        assert_ne!(verdicts(&s, &a, ss)[1], Verdict::Arena);
        s.contents.ledger.refused.remove(&(BASE, 1, 1));
        assert_eq!(verdicts(&s, &a, ss)[1], Verdict::Arena);
        // Another frame: the pin is of the frame it was made in.
        s.contents.frame_no += 1;
        assert_ne!(verdicts(&s, &a, ss)[1], Verdict::Arena);
        s.contents.frame_no -= 1;
        assert_eq!(verdicts(&s, &a, ss)[1], Verdict::Arena);
        // A recorded write of the layer after the mark: the image's bytes are newer again and are written back.
        s.contents.ledger.record_levels(BASE, 0, 2, (1, 1));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert!(s.guest_sync_owed_of(&a, layer1));
        done(s);
        // A writer fetched level 2 for writing and recorded no row of it (skipped): its bytes are in neither copy, the verdict is unchanged.
        let (mut s, a, ss) = store(|e| e.native_made = true);
        s.contents.ledger.record_levels(BASE, 0, 1, (0, 2));
        s.contents.ledger.attempted.insert((BASE, 2));
        let before = verdicts(&s, &a, ss)[1];
        assert_ne!(before, Verdict::Arena);
        s.refill_mark_cells(BASE, &(0..3).map(|l| (l, 1)).collect::<Set<(u32, u32)>>());
        assert_eq!(verdicts(&s, &a, ss)[1], before);
        done(s);
    }

    /// pm11vi gfx#2064: the four-layer R32 image 0x10cbb00000, written by a compute dispatch after the fill under it, was the one layer the
    /// refill's sync refused (`image_two_homes`): the live arena keeps no write stamps. The homes table orders the same writes by the same
    /// clock, so a layer no Arena home is newer than is the image's and is written back, in the parts the newer Arena homes leave it, and a
    /// layer they cover whole is the arena's. Without a known reach for the arena's pending writes, a store not tracking the live
    /// writes, a layer with no write stamp, a write unplaced or of unknown extent since, or a newer home that is another surface's or
    /// a writer that did not run, the refusal stands (negatives).
    #[test]
    fn the_homes_table_orders_the_buffer_writes_a_stamp_less_live_arena_cannot() {
        use crate::gpu::native_frame::images::ledger::homes::Home;
        /// The live arena's view: no write stamps; pending writes of a known reach (none here) when `known`.
        struct Live(Stamped, bool);
        impl Arena for Live {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.0.run.locate(r) }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.0.run.read(r, out) }
            fn save_hole(&self, r: GuestRange) -> Option<&str> { self.0.run.save_hole(r) }
            fn gpu_pending_write_pieces(&self, _: GuestRange) -> Option<Vec<(u64, u64)>> { self.1.then(Vec::new) }
        }
        let two = Verdict::Refuse(name::IMAGE_TWO_HOMES);
        let (mut s, a, ss) = store(|_| {});
        let (known, unknown) = (Live(a, true), Live(Stamped::new(BASE, 4 * ss as usize, Vec::new()), false));
        s.track_writers();
        s.retirement.live_retire = true;
        let verdicts = |s: &CensusImages, arena: &Live| -> Vec<Verdict> {
            let e = &s.active.surfaces[&BASE];
            (0..2).map(|l| s.layer_verdict(arena, BASE, e, l)).collect()
        };
        let layer = |l: u64| GuestRange { base: BASE + l * ss, len: ss };
        let stamp_of = |s: &CensusImages, l: u32| s.layer_stamp(BASE, &s.active.surfaces[&BASE], l);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        // Control: the arena holds writes of unknown reach, so nothing is ordered and both layers stay refused.
        assert_eq!(verdicts(&s, &unknown), vec![two; 2]);
        assert_eq!(s.homes_newer_pieces(&unknown, BASE, layer(1), stamp_of(&s, 1)), None);
        // Positive: no home newer than the image's write, so the image's bytes are the newest and both layers are written back.
        assert_eq!(s.homes_newer_pieces(&known, BASE, layer(1), stamp_of(&s, 1)), Some(vec![]));
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        assert!(s.guest_sync_owed_of(&known, GuestRange { base: BASE, len: 2 * ss }));
        // An Arena home older than the image's write (a fill under it) leaves the image the newest.
        let fill = issue::arena::write_stamp();
        s.contents.ledger.homes.put(BASE, BASE + 2 * ss, Home::Arena, fill);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert!(stamp_of(&s, 0) > fill && stamp_of(&s, 1) > fill);
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        // A buffer write after the image's, over half of layer 1: layer 1 is written back in the other half only.
        let half = (BASE + ss, BASE + ss + ss / 2);
        s.contents.ledger.homes.put(half.0, half.1, Home::Arena, issue::arena::write_stamp());
        assert_eq!(s.homes_newer_pieces(&known, BASE, layer(1), stamp_of(&s, 1)), Some(vec![half]));
        assert_eq!(s.homes_newer_pieces(&known, BASE, layer(0), stamp_of(&s, 0)), Some(vec![]));
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        // Two adjacent newer writes are one part; the writes covering the layer whole make it the arena's.
        s.contents.ledger.homes.put(half.1, BASE + 2 * ss, Home::Arena, issue::arena::write_stamp());
        assert_eq!(s.homes_newer_pieces(&known, BASE, layer(1), stamp_of(&s, 1)), Some(vec![(BASE + ss, BASE + 2 * ss)]));
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image, Verdict::Arena]);
        // The image newer again than every write: the image's.
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        // Negatives: a newer home that is not the arena's or this image's keeps the refusal.
        s.contents.ledger.homes.put(half.0, half.1, Home::Cell { base: BASE + 0x40_0000, level: 0, layer: 0 }, issue::arena::write_stamp());
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image, two]);
        s.contents.ledger.homes.put(half.0, half.1, Home::Unknown(hole::READ_BEFORE_WRITE), issue::arena::write_stamp());
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image, two]);
        // The image's own newer home is its own.
        s.contents.ledger.homes.put(half.0, half.1, Home::Cell { base: BASE, level: 0, layer: 1 }, issue::arena::write_stamp());
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        // A write the table could not place, a write of unknown extent since the layer's write, and a store that does not track the live
        // writes each keep the refusal.
        s.contents.ledger.homes.unplaced += 1;
        assert_eq!(verdicts(&s, &known), vec![two; 2]);
        s.contents.ledger.homes.unplaced -= 1;
        assert_eq!(verdicts(&s, &known), vec![Verdict::Image; 2]);
        s.retirement.live_retire = false;
        assert_eq!(verdicts(&s, &known), vec![two; 2]);
        s.retirement.live_retire = true;
        s.memory_write_unknown();
        for l in 0..2 {
            assert_eq!(s.homes_newer_pieces(&known, BASE, layer(l.into()), stamp_of(&s, l)), None);
        }
        assert_eq!(verdicts(&s, &known), vec![two; 2]);
        // The image written again after that unknown write is ordered against the table's writes once more.
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        for l in 0..2 {
            assert_eq!(s.homes_newer_pieces(&known, BASE, layer(l.into()), stamp_of(&s, l)), Some(vec![]));
        }
        done(s);
        // A layer with no write stamp of this frame (the contents the save holds of it) has no order against the writes of the table.
        let (mut s, a, ss) = store(|e| e.saved_gpu = true);
        s.track_writers();
        s.retirement.live_retire = true;
        for level in 0..s.active.surfaces[&BASE].levels {
            for layer in 0..2 {
                s.contents.ledger.initialize_cell((BASE, level, layer));
            }
        }
        let known = Live(a, true);
        assert_eq!(s.layer_stamp(BASE, &s.active.surfaces[&BASE], 0), 0);
        assert_eq!(s.homes_newer_pieces(&known, BASE, GuestRange { base: BASE, len: ss }, 0), None);
        assert_eq!(s.layer_verdict(&known, BASE, &s.active.surfaces[&BASE], 0), two);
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
        // Only some levels written, the rest never filled and never written (fixlive6): the memory of those levels is the arena's, the image's own
        // level is given, and the layer is the image's (`heldlevels.rs`).
        let (mut s, a, ss) = store(|e| e.filled = (0, 0));
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        // A level a writer attempted and nothing proved is the memory's of nobody (it may hold some of the writer's texels): refused as it was.
        s.contents.ledger.attempted.insert((BASE, 1));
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
        // Levels never filled. A compressed surface is asked by a buffer reader (`heldlevels::asked_by`, fixlive6d: no metadata field in a buffer
        // descriptor), so a level no upload, row or attempt ever reached is the memory's as stored: the arena's, not a refusal, exactly as for the
        // plain surface (`what_cannot_be_given_exactly_is_refused_by_name`). The proof is present: the layer is the image's, level 0 being given.
        let (mut s2, a2, ss2) = store(|e| {
            e.dcc = true;
            e.filled = (0, 0);
        });
        s2.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        let held = |s: &CensusImages, r: heldlevels::Reader| s.never_held_mask(BASE, &s.active.surfaces[&BASE], r);
        assert_eq!(held(&s2, heldlevels::Reader::Buffer), 0b110);
        assert_eq!(verdicts(&s2, &a2, ss2), vec![Verdict::Image; 2]);
        // The proof absent, same surface: a T# that enables compression is not asked (the TA decompresses by keys the plain copy does not model).
        assert_eq!(held(&s2, heldlevels::Reader::Texture { meta: true }), 0);
        // Negative: a writer attempted level 1 and nothing proved it, so it is not never held (it may hold some of the writer's texels) and the
        // level nobody filled is refused by name; level 2 stays never held and is not the reason.
        s2.contents.ledger.attempted.insert((BASE, 1));
        assert_eq!(held(&s2, heldlevels::Reader::Buffer), 0b100);
        assert_eq!(verdicts(&s2, &a2, ss2), vec![Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED); 2]);
        // The same attempt on a surface with no compression flag gives the same refusal: the flag neither admits nor adds a refusal here.
        let (mut s3, a3, ss3) = store(|e| e.filled = (0, 0));
        s3.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        s3.contents.ledger.attempted.insert((BASE, 1));
        assert_eq!(verdicts(&s3, &a3, ss3), verdicts(&s2, &a2, ss2));
        done(s);
        done(s2);
        done(s3);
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

    /// Integration B1a (live17 Z): the game's clear registers ride into the pending fill table with every fill the store is told of (a dispatch
    /// fill, a CP or DMA fill), and the sampled depth read names the interior depth and the stencil value from them: an interior depth word
    /// and a stencil-results word now read as clears of the game's values. Must change nothing: a fill told without registers has none and
    /// those words keep their refusals; a later fill over the same bytes takes the place of both the word and the registers.
    #[test]
    fn a_fill_keeps_the_game_clear_registers_and_a_sampled_depth_read_clears_to_them() {
        use crate::gpu::native_frame::images::depth_layout::sampled_parts;
        use crate::gpu::native_frame::images::sparse::depth_remap::TileWord;
        use crate::gpu::native_frame::metaclear::{self, ClearRegs, Found};
        let regs = |depth: f32, stencil: Option<u32>| ClearRegs { depth_bits: depth.to_bits(), stencil_clear: stencil };
        let (a, b, c) = (0x1031_0000_00u64, 0x1032_0000_00u64, 0x1033_0000_00u64);
        let range = |base: u64| GuestRange { base, len: 0x1000 };
        let mut s = CensusImages::with_diagnostics();
        let arena = OrderedFills(0);
        let mut rec = NoteRecorder::default();
        let held = |s: &CensusImages, base: u64| match s.refills.meta.find(base, base + 0x1000) {
            Found::Whole(fill) => (fill, s.refills.meta.regs_of(&fill)),
            other => panic!("{other:?}"),
        };
        let (d32, d32s8) = (vk::Format::D32_SFLOAT, vk::Format::D32_SFLOAT_S8_UINT);
        let half = metaclear::htile_word(0.5, false);
        let half_and_stencil = metaclear::htile_word(0.5, true);
        {
            // A dispatch's fill, with the registers its dispatch held: an interior depth.
            let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut Sink };
            s.dispatch_fill(&mut io, range(a), half, None, None, Some(regs(0.5, None)));
        }
        let (fill, held_regs) = held(&s, a);
        assert_eq!(held_regs, Some(regs(0.5, None)));
        assert_eq!(sampled_parts(fill.word, d32, false, held_regs).map(|p| p.depth), Ok(TileWord::Clear(0.5f32.to_bits())));
        // A CP or DMA fill (the plain metadata route), with a stencil register: a stencil-results word clears both aspects.
        s.meta_filled_with(range(b), half_and_stencil, Some(regs(0.5, Some(7))));
        let (fill, held_regs) = held(&s, b);
        let parts = sampled_parts(fill.word, d32s8, true, held_regs).unwrap();
        assert_eq!((parts.depth, parts.stencil, parts.stencil_clear), (TileWord::Clear(0.5f32.to_bits()), Some(TileWord::Clear(7)), 7));
        // A fill told without registers has none, and the same words keep the refusals they had.
        s.meta_filled(range(c), half);
        let (fill, held_regs) = held(&s, c);
        assert_eq!(held_regs, None);
        assert!(sampled_parts(fill.word, d32, false, held_regs).is_err());
        assert!(sampled_parts(half_and_stencil, d32s8, true, held_regs).is_err());
        // A later fill over the same bytes replaces the word and the registers; the other bytes keep theirs.
        s.meta_filled_with(range(a), 0, None);
        assert_eq!(held(&s, a).1, None);
        assert_eq!(held(&s, b).1, Some(regs(0.5, Some(7))));
    }

    // ---- G487 carry (unit N4). Not run in the lane (G484); the merge runs the filter `n20n4_`. ----

    /// Records the fills a sync asks for (offset, length, word) and nothing else.
    #[derive(Default)]
    struct FillRecorder(Vec<(u64, u64, u32)>);

    impl Recorder for FillRecorder {
        fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::from_raw(1) }
        fn buffer_use(&mut self, _: BufRef, _: Use) { panic!("no buffer use") }
        fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) { panic!("no image use") }
        fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { panic!("no CP write") }
        fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { panic!("no CP copy") }
        fn cp_fill(&mut self, dst: BufRef, value: u32) -> Result<(), &'static str> {
            self.0.push((dst.offset, dst.len, value));
            Ok(())
        }
        fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { panic!("no readback") }
    }

    /// R9 under carry: a layer whose guest layout the engine cannot name (no layout, or an element that is not the format's) is the memory as the
    /// game holds it: no refusal, the sync is still asked (it counts, one owed-read note a layer), and a pointer is not cut at it. Strict (carry off)
    /// refuses each by its own name and cuts there (must change nothing). A stand-in (`stand.on`) is not carry.
    #[test]
    fn n20n4_carry_gives_the_memory_for_a_layout_the_engine_cannot_name() {
        let cases: [(&str, fn(&mut Entry), &'static str); 2] = [
            ("no layout", |e| e.layout = Err(crate::gpu::native_frame::detile::Refusal::FormatUnmapped), name::IMAGE_GUEST_LAYOUT_UNKNOWN),
            ("an element that is not the format's", |e| e.format = vk::Format::R8_UNORM, name::IMAGE_GUEST_FORMAT),
        ];
        for (what, edit, strict_name) in cases {
            let (mut s, a, ss) = store(edit);
            s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
            let all = GuestRange { base: BASE, len: 2 * ss };
            let first = |s: &CensusImages| s.layer_verdict(&a, BASE, &s.active.surfaces[&BASE], 0);
            assert_eq!(first(&s), Verdict::Refuse(strict_name), "{what}: strict refuses");
            assert_eq!(s.guest_sync_refusal_of(&a, all), Some(strict_name), "{what}");
            assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), Some(BASE), "{what}: strict cuts a pointer there");
            assert!(s.guest_sync_layers::<true>(&a, all, None).is_err(), "{what}");
            // A stand-in is not carry.
            s.stand.carry = true;
            s.stand.on = true;
            assert_eq!(first(&s), Verdict::Refuse(strict_name), "{what}: run-all keeps its answer");
            s.stand.on = false;
            assert_eq!(first(&s), Verdict::AsIs(GUEST_LAYOUT_AS_IS), "{what}");
            assert_eq!(s.guest_sync_refusal_of(&a, all), None, "{what}");
            assert!(s.guest_sync_owed_of(&a, all), "{what}: the layer is still owed a sync call, which counts it");
            assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), None, "{what}: the memory is the layer's, no cut");
            // A real sync request (COLLECT) gives no layer to copy and notes each layer given as the memory holds it.
            assert!(s.stand.owed.borrow().is_empty());
            let plan = s.guest_sync_layers::<true>(&a, all, None).unwrap();
            assert!(plan.is_empty(), "{what}: nothing is copied");
            let owed = s.stand.owed.borrow();
            assert!(!owed.is_empty() && owed.iter().all(|&(n, at)| n == GUEST_LAYOUT_AS_IS && at >= BASE), "{what}: {owed:?}");
            drop(owed);
            assert!(CARRY_LAYERS_AS_IS.load(std::sync::atomic::Ordering::Relaxed) >= 1);
            s.stand.owed.borrow_mut().clear();
            done(s);
        }
    }

    /// The meta range of a colour compressed surface and the data of one layer of it, in one read: under carry the sync answers the range keys
    /// uncompressed (one `cp_fill` of 0xFF over the metadata), strict answers nothing. The same for a range of whole dwords inside the metadata only.
    #[test]
    fn n20n4_carry_answers_keys_uncompressed_for_the_metadata_of_plain_served_data() {
        let (mut s, a, ss) = store(|e| e.dcc = true);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let meta = GuestRange { base: BASE + 2 * ss, len: 0x1000 };
        s.meta_note_dcc(BASE, meta.base, meta.len);
        let read = GuestRange { base: BASE + ss, len: ss + 0x1000 };
        let over = s.over(read.base, read.base + read.len);
        assert_eq!(over, vec![BASE]);
        assert!(s.key_spans(&a, read, &over).is_empty(), "strict answers no keys");
        let mut recorder = FillRecorder::default();
        assert_eq!(s.serve_keys(&mut Io { arena: &a, rec: &mut recorder, holes: &mut Sink }, read), Ok(0));
        assert!(recorder.0.is_empty());

        s.stand.carry = true;
        assert_eq!(s.key_spans(&a, read, &over), vec![meta]);
        assert!(s.guest_sync_owed_of(&a, read));
        assert_eq!(s.serve_keys(&mut Io { arena: &a, rec: &mut recorder, holes: &mut Sink }, read), Ok(1));
        assert_eq!(recorder.0, vec![(2 * ss, 0x1000, u32::MAX)], "every byte of the metadata is 0xFF");
        assert!(CARRY_KEYS_SERVED.load(std::sync::atomic::Ordering::Relaxed) >= 1);

        // A read that holds only part of the metadata (its last byte inside the fifth dword) is answered in whole dwords inside the metadata
        // range, and only a read that also meets the surface's data (the DCC range of a colour surface is found through its data).
        let part = GuestRange { base: BASE + 2 * ss - 2, len: 0x15 };
        let over = s.over(part.base, part.base + part.len);
        assert_eq!(s.key_spans(&a, part, &over), vec![GuestRange { base: meta.base, len: 0x14 }]);
        let only = GuestRange { base: meta.base + 6, len: 0x13 };
        let over = s.over(only.base, only.base + only.len);
        assert!(over.is_empty() && s.key_spans(&a, only, &over).is_empty(), "the metadata alone, no data of the surface: the memory as it is");

        // A metadata range that is not dword aligned has no fill form: left as the memory holds it.
        s.meta_note_dcc(BASE, meta.base + 2, 0x1000);
        let over = s.over(read.base, read.base + read.len);
        assert!(s.key_spans(&a, read, &over).is_empty());
        done(s);
    }

    /// The keys are answered only for the blocks the image gives plain: a surface no command wrote (the memory holds it) and a read that meets no
    /// metadata answer nothing. A plain surface without DCC has no metadata to answer.
    #[test]
    fn n20n4_carry_answers_no_keys_where_the_image_gives_nothing() {
        // A compressed surface the image never wrote: its layers are the arena's, so are its keys.
        let (mut s, a, ss) = store(|e| e.dcc = true);
        let meta = GuestRange { base: BASE + 2 * ss, len: 0x1000 };
        s.meta_note_dcc(BASE, meta.base, meta.len);
        s.stand.carry = true;
        let read = GuestRange { base: BASE + ss, len: ss + 0x1000 };
        let over = s.over(read.base, read.base + read.len);
        assert!(s.key_spans(&a, read, &over).is_empty());
        done(s);
        // A surface the image wrote that holds no DCC range (never bound as a target): nothing to answer.
        let (mut s, a, ss) = store(|e| e.dcc = true);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        s.stand.carry = true;
        let read = GuestRange { base: BASE, len: 2 * ss + 0x1000 };
        let over = s.over(read.base, read.base + read.len);
        assert!(s.key_spans(&a, read, &over).is_empty());
        // The read meets the data only: no metadata, no keys.
        s.meta_note_dcc(BASE, BASE + 3 * ss, 0x1000);
        let read = GuestRange { base: BASE, len: ss };
        let over = s.over(read.base, read.base + read.len);
        assert!(s.key_spans(&a, read, &over).is_empty());
        // An empty read.
        let empty = GuestRange { base: BASE, len: 0 };
        assert!(s.key_spans(&a, empty, &over).is_empty());
        done(s);
    }

    // ---- G487 carry (unit N4b). Not run in the lane (G484); the merge runs the filter `n20n4b_`. ----

    /// The verdicts of layers 0 and 1 of the surface at `BASE` with carry off, then on, then with a stand-in on (which is not carry).
    fn strict_carry_stand_in(s: &mut CensusImages, a: &Stamped, ss: u64) -> (Vec<Verdict>, Vec<Verdict>, Vec<Verdict>) {
        let strict = verdicts(s, a, ss);
        s.stand.carry = true;
        let carry = verdicts(s, a, ss);
        s.stand.on = true;
        let stand_in = verdicts(s, a, ss);
        s.stand.on = false;
        (strict, carry, stand_in)
    }

    /// A volume of 64x64x64 RGBA8 with 7 levels (sw mode 9): levels 0 and 1 are laid out whole, levels 2 to 6 share the mip tail's block.
    fn volume_store(levels: u32, slices: u32) -> (CensusImages, Stamped, u64) {
        let layout = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: 64, height: 64, levels, slices, linear_pitch: None }).expect("volume layout");
        let ss = layout.slice_size;
        let mut e = entry(BASE, layout, levels, 1);
        (e.volume, e.depth) = (true, slices);
        let mut s = CensusImages::with_diagnostics();
        s.surf_insert(BASE, e);
        (s, Stamped::new(BASE, ss as usize, Vec::new()), ss)
    }

    /// N4b item 1, a volume with a mip tail: strict refuses `image_guest_volume_tail` as before. Under carry the layer is the image's (its non-tail levels
    /// are the kernel's volume words), and each tail level is left as the memory holds it, by the reason `guest_volume_tail`; the sync plan holds the layer.
    /// Must change nothing: a volume of one level (no tail) is the image's under strict and carry alike; a stand-in is not carry.
    #[test]
    fn n20n4b_carry_gives_the_non_tail_levels_of_a_volume_and_the_memory_for_its_tail() {
        let (mut s, a, ss) = volume_store(7, 64);
        s.contents.ledger.record_levels(BASE, 0, 6, (0, 1));
        let e = &s.active.surfaces[&BASE];
        let tails: Vec<bool> = e.layout.as_ref().unwrap().mips.iter().map(|m| m.tail.is_some()).collect();
        assert_eq!(tails, [false, false, true, true, true, true, true], "the layout this test stands on");
        let first = |s: &CensusImages| s.layer_verdict(&a, BASE, &s.active.surfaces[&BASE], 0);
        assert_eq!(first(&s), Verdict::Refuse(name::IMAGE_GUEST_VOLUME_TAIL), "strict refuses");
        s.stand.carry = true;
        s.stand.on = true;
        assert_eq!(first(&s), Verdict::Refuse(name::IMAGE_GUEST_VOLUME_TAIL), "a stand-in keeps the strict answer");
        s.stand.on = false;
        assert_eq!(first(&s), Verdict::Image, "carry: the non-tail levels are the image's");
        let e = &s.active.surfaces[&BASE];
        let layout = e.layout.as_ref().unwrap();
        let left: Vec<Option<&str>> = (0..7).map(|l| s.carry_level_skip(BASE, e, layout, 0, l)).collect();
        assert_eq!(left, [None, None, Some(GUEST_VOLUME_TAIL_AS_IS), Some(GUEST_VOLUME_TAIL_AS_IS), Some(GUEST_VOLUME_TAIL_AS_IS), Some(GUEST_VOLUME_TAIL_AS_IS), Some(GUEST_VOLUME_TAIL_AS_IS)]);
        let all = GuestRange { base: BASE, len: ss };
        assert_eq!(s.guest_sync_refusal_of(&a, all), None);
        assert!(s.guest_sync_owed_of(&a, all));
        assert_eq!(s.guest_sync_layers::<true>(&a, all, None), Ok(vec![(BASE, vec![0])]), "the volume is synced, not skipped");
        done(s);

        // A volume of one level has no tail: the same verdict either way.
        let (mut s, a, ss) = volume_store(1, 8);
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 1));
        let first = |s: &CensusImages| s.layer_verdict(&a, BASE, &s.active.surfaces[&BASE], 0);
        assert_eq!(first(&s), Verdict::Image);
        s.stand.carry = true;
        assert_eq!(first(&s), Verdict::Image);
        let e = &s.active.surfaces[&BASE];
        assert_eq!(s.carry_level_skip(BASE, e, e.layout.as_ref().unwrap(), 0, 0), None);
        assert_eq!(s.guest_sync_layers::<true>(&a, GuestRange { base: BASE, len: ss }, None), Ok(vec![(BASE, vec![0])]));
        done(s);
    }

    /// N4b item 2, `image_contents_unproven` and `texture_view_unfilled`: strict refuses as before. Under carry the levels the image holds and proves are the
    /// image's, and a level nothing proved is the memory's as it is (the reason `guest_contents_unproven`); a layer none of whose levels is proven is the
    /// memory's whole (`Verdict::AsIs`), is still owed a sync call that counts it, and does not cut a pointer.
    #[test]
    fn n20n4b_carry_gives_the_proven_levels_and_the_memory_for_the_unproven() {
        // Level 0 written and filled, level 1 attempted by a writer and proven by nothing, level 2 never held: strict refuses the layer, carry gives level 0.
        let (mut s, a, ss) = store(|e| e.filled = (0, 0));
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        s.contents.ledger.attempted.insert((BASE, 1));
        let (strict, carry, stand_in) = strict_carry_stand_in(&mut s, &a, ss);
        assert_eq!(strict, vec![Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED); 2]);
        assert_eq!(stand_in, strict, "a stand-in is not carry");
        assert_eq!(carry, vec![Verdict::Image; 2]);
        let e = &s.active.surfaces[&BASE];
        let layout = e.layout.as_ref().unwrap();
        assert_eq!(s.carry_level_skip(BASE, e, layout, 0, 0), None);
        assert_eq!(s.carry_level_skip(BASE, e, layout, 0, 1), Some(GUEST_CONTENTS_UNPROVEN_AS_IS));
        assert_eq!(s.carry_level_skip(BASE, e, layout, 0, 9), Some(GUEST_CONTENTS_UNPROVEN_AS_IS), "a level beyond the image's chain holds nothing");
        done(s);

        // Nothing proved at all (made with a hole, no command wrote it): strict names the hole, carry gives the memory, counted, and the layer is no cut.
        let (mut s, a, ss) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, true);
        let e = s.active.surfaces.get_mut(&BASE).unwrap();
        e.created_holes = true;
        e.pending.push(name::TARGET_HTILE.into());
        e.saved_gpu = true;
        let all = GuestRange { base: BASE, len: 2 * ss };
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(hole::IMAGE_CONTENTS_UNPROVEN); 2]);
        s.stand.carry = true;
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::AsIs(GUEST_CONTENTS_UNPROVEN_AS_IS); 2]);
        assert_eq!(s.guest_sync_refusal_of(&a, all), None);
        assert!(s.stand.owed.borrow().is_empty());
        assert_eq!(s.guest_sync_layers::<true>(&a, all, None), Ok(Vec::new()), "nothing is copied");
        let owed = s.stand.owed.borrow();
        assert!(!owed.is_empty() && owed.iter().all(|&(n, at)| n == GUEST_CONTENTS_UNPROVEN_AS_IS && at >= BASE), "{owed:?}");
        drop(owed);
        s.stand.owed.borrow_mut().clear();
    }

    /// N4b item 3, the depth plane: a layer with no guest depth plane (a format with no console depth layout, a stencil-only image) is refused
    /// `image_guest_depth_unserved` by strict and is the memory's as it is under carry, without a refusal of the read or a cut. A depth layer that has its
    /// plane is the image's under both (must change nothing).
    #[test]
    fn n20n4b_carry_gives_the_memory_for_a_depth_plane_the_engine_cannot_lay_out() {
        let (mut s, a, ss) = store(|e| e.aspect = vk::ImageAspectFlags::DEPTH);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let (strict, carry, stand_in) = strict_carry_stand_in(&mut s, &a, ss);
        assert_eq!(strict, vec![Verdict::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED); 2]);
        assert_eq!(stand_in, strict);
        assert_eq!(carry, vec![Verdict::AsIs(GUEST_DEPTH_UNSERVED_AS_IS); 2]);
        let all = GuestRange { base: BASE, len: 2 * ss };
        s.stand.carry = false;
        assert_eq!(s.guest_sync_refusal_of(&a, all), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
        assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), Some(BASE), "strict cuts a pointer there");
        s.stand.carry = true;
        assert_eq!(s.guest_sync_refusal_of(&a, all), None);
        assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), None);
        done(s);
        // A depth image with its plane: the same verdict either way.
        let (mut s, a, ss) = GuestDepthFixture::target(vk::Format::D32_SFLOAT, false, false);
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        let (strict, carry, _) = strict_carry_stand_in(&mut s, &a, ss);
        assert_eq!((strict, carry), (vec![Verdict::Image; 2], vec![Verdict::Image; 2]));
    }

    /// N4b item 3, the stencil plane: a depth image whose stencil plane has no layout of the engine's (`stencil_aux_refusal`: `image_guest_depth_unserved`)
    /// refuses a read of the plane under strict. Under carry the read is not refused, the sync is owed (it counts, `carried_stencil`), and the memory is the
    /// plane's. A read beside the plane names nothing.
    #[test]
    fn n20n4b_carry_gives_the_memory_for_a_stencil_plane_the_engine_cannot_lay_out() {
        let (mut s, a, _) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, false);
        s.active.surfaces.get_mut(&BASE).unwrap().depth_layout.as_mut().unwrap().stencil = None;
        let (plane, _) = s.active.surfaces[&BASE].stencil.expect("the entry names its stencil memory");
        let r = GuestRange { base: plane, len: 0x100 };
        assert_eq!(s.guest_sync_refusal_of(&a, r), Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "strict refuses");
        assert!(s.carried_stencil(&a, r).is_empty());
        s.stand.carry = true;
        assert_eq!(s.guest_sync_refusal_of(&a, r), None);
        assert_eq!(s.carried_stencil(&a, r), vec![plane]);
        assert!(s.guest_sync_owed_of(&a, r), "the sync is asked, which counts it");
        s.stand.on = true;
        assert_eq!(s.guest_sync_refusal_of(&a, r), Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "a stand-in is not carry");
        assert!(s.carried_stencil(&a, r).is_empty());
        s.stand.on = false;
        let beside = GuestRange { base: BASE + 0x80_0000, len: 0x100 };
        assert!(s.carried_stencil(&a, beside).is_empty());
    }

    /// N4b item 3, the multisample routes: a multisampled layer the device offers no way to read (no storage view, no attachment pass) is refused by the
    /// route's name under strict and is the memory's as it is under carry. A layer that has a route (a storage view and the kernels) is the image's under
    /// both (must change nothing).
    #[test]
    fn n20n4b_carry_gives_the_memory_for_a_multisample_layer_the_device_has_no_route_for() {
        let (mut s, a, ss) = store(|e| e.samples = 4);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let (strict, carry, stand_in) = strict_carry_stand_in(&mut s, &a, ss);
        assert_eq!(strict, vec![Verdict::Refuse(name::IMAGE_MSAA_STORAGE); 2]);
        assert_eq!(stand_in, strict);
        assert_eq!(carry, vec![Verdict::AsIs(GUEST_MSAA_ROUTE_AS_IS); 2]);
        done(s);
        let (mut s, a, _) = store(|e| {
            e.samples = 4;
            e.msaa_storage = true;
        });
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        for carry in [false, true] {
            s.stand.carry = carry;
            let e = &s.active.surfaces[&BASE];
            assert_eq!(s.layer_verdict_with(&a, BASE, e, 0, || true), Verdict::Image, "carry {carry}");
        }
        done(s);
    }

    /// N4b item 1, `image_guest_format`: the repacked 10_10_10_2 texel is not a format the engine converts. The image holds it rotated by two bits in an
    /// `A2B10G10R10` format of the same four bytes, the kernel's words carry the rotate bit, and the layer is the image's under strict and carry alike. The
    /// layouts that do give the refusal are the engine's own mismatches (a depth image held in a size other than the layout's, an image whose format is not
    /// the layout's): the memory as it is under carry. Every guest colour format the engine can make has the element size of its layout, so no game value
    /// reaches the refusal through a colour format.
    #[test]
    fn n20n4b_a_repacked_texel_is_exported_and_only_an_engine_mismatch_is_the_memory() {
        let layout = layout_of(27, 44, 64, 64, 1, 2);
        assert!(layout.repack && layout.elem_log2 == 2);
        let words = layout.device_words(0, 0, 0, layout.slice_size).expect("the kernel takes a repacked layout");
        assert_ne!(words[6] & rdna::kernels::DETILE_NATIVE_ROTATE, 0, "the kernel rotates the texel back to the guest's bits");
        let ss = layout.slice_size;
        let mut e = entry(BASE, layout, 1, 2);
        e.format = vk::Format::A2B10G10R10_UNORM_PACK32;
        let mut s = CensusImages::with_diagnostics();
        s.surf_insert(BASE, e);
        let a = Stamped::new(BASE, 2 * ss as usize, Vec::new());
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        let (strict, carry, _) = strict_carry_stand_in(&mut s, &a, ss);
        assert_eq!((strict, carry), (vec![Verdict::Image; 2], vec![Verdict::Image; 2]));
        done(s);

        // A depth image held as 32-bit float under a 2-byte layout: the engine's own mismatch.
        let (mut s, a, ss16) = GuestDepthFixture::target(vk::Format::D16_UNORM, false, false);
        s.active.surfaces.get_mut(&BASE).unwrap().format = vk::Format::D32_SFLOAT;
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        let (strict, carry, _) = strict_carry_stand_in(&mut s, &a, ss16);
        assert_eq!((strict, carry), (vec![Verdict::Refuse(name::IMAGE_GUEST_FORMAT); 2], vec![Verdict::AsIs(GUEST_LAYOUT_AS_IS); 2]));
        drop(s);

        // Every guest format that has a layout element and a Vulkan format has the same bytes in both.
        let mut mismatched = Vec::new();
        for id in 0..512u16 {
            let (Ok((elem_log2, _)), Ok(native)) = (crate::gpu::native_frame::detile::format_elem(id), vkformat::preferred(id)) else { continue };
            if let Some(bytes) = format_table::aspect_bytes(native.format, vk::ImageAspectFlags::COLOR)
                && u64::from(bytes) != 1u64 << elem_log2
            {
                mismatched.push((id, native.format, bytes, 1u64 << elem_log2));
            }
        }
        assert!(mismatched.is_empty(), "guest formats whose Vulkan texel is not the layout's element: {mismatched:?}");
    }

    /// N4b item 5, the HTILE branch of `key_spans` (the plane index, not the DCC walk): under carry the HTILE range of a depth surface whose newest bytes
    /// are the engine's image is answered keys uncompressed in whole dwords inside the range, read alone or with the data. Strict answers nothing; a surface
    /// the image holds nothing of (no command wrote it) leaves its HTILE as the memory holds it; a stand-in is not carry; an empty read names nothing.
    #[test]
    fn n20n4b_carry_answers_the_htile_of_a_depth_surface_the_image_holds() {
        let (mut s, a, ss) = GuestDepthFixture::target(vk::Format::D32_SFLOAT_S8_UINT, true, true);
        let (mb, ml) = s.active.surfaces[&BASE].metadata_range().expect("the target has HTILE");
        let meta = GuestRange { base: mb, len: ml };
        assert!(ml >= 0x10 && ml % 4 == 0 && mb % 4 == 0 && mb >= BASE + 2 * ss, "the range this test stands on: {meta:?}");
        let whole = |s: &CensusImages, r: GuestRange| s.key_spans(&a, r, &s.over(r.base, r.base + r.len));
        // The memory holds the surface (no command wrote it): nothing is answered even under carry.
        s.stand.carry = true;
        assert!(whole(&s, meta).is_empty(), "the image holds nothing, so the keys are the memory's");
        s.stand.carry = false;
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        assert!(whole(&s, meta).is_empty(), "strict answers no keys");
        s.stand.carry = true;
        s.stand.on = true;
        assert!(whole(&s, meta).is_empty(), "a stand-in is not carry");
        s.stand.on = false;
        // The whole HTILE range, alone.
        assert_eq!(whole(&s, meta), vec![meta]);
        assert!(s.guest_sync_owed_of(&a, meta), "the sync is asked");
        // Part of it: whole dwords inside the range (the partial dwords at both ends are filled whole), never outside.
        let part = GuestRange { base: meta.base + 6, len: 9 };
        assert_eq!(whole(&s, part), vec![GuestRange { base: meta.base + 4, len: 12 }]);
        // The data of the surface and the first bytes of the HTILE in one read: only the HTILE bytes are answered.
        let both = GuestRange { base: meta.base - 8, len: 8 + 6 };
        let got = s.key_spans(&a, both, &[BASE]);
        assert_eq!(got, vec![GuestRange { base: meta.base, len: 8 }]);
        // An empty read, and a read that ends where the range starts.
        assert!(whole(&s, GuestRange { base: meta.base, len: 0 }).is_empty());
        assert!(whole(&s, GuestRange { base: meta.base - 0x10, len: 0x10 }).is_empty());
        // A buffer write of the game's own over the range (a receipted fill) would keep the memory's keys (`meta_supplied`); with no tracking, none is seen.
        assert!(!s.meta_supplied(&a, meta.base, meta.base + 4));
    }

    /// N4b item 4: the store names the carry a caller of `transfer_planner_carrying` passes: on only when the live store carries and no stand-in is on.
    #[test]
    fn n20n4b_the_planner_carry_flag_follows_the_store() {
        let (mut s, _, _) = store(|_| {});
        assert!(!s.planner_carry());
        s.stand.carry = true;
        assert!(s.planner_carry());
        s.stand.on = true;
        assert!(!s.planner_carry());
        done(s);
    }
}
