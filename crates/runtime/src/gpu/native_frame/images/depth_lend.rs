//! One depth image for a depth plane that a shader stored through a colour T# and the game then binds as depth again.
//!
//! A store cannot go into a depth image (Vulkan spec, "Format Features": `VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT` is not required of
//! the depth formats), so `depth_plane_to_colour` copies the plane into a colour image of the T# (`planes.rs`). A depth image
//! that HTILE backs on the guest cannot be made again from the save and then take the colour bytes: a colour image holds no HTILE,
//! so the storage proof (`PlaneLayout::colour_source`) refuses it by name (`target_depth_storage_changed`). A PC engine keeps one
//! depth image for the depth surface: the export LENDS the depth image (it is not buried, and it leaves the store), and the bind
//! takes it back and copies the colour bytes into its depth aspect (the alias route, `import_plane`). Its storage is the same image's,
//! so there is no storage change to prove again.
//!
//! The HTILE premise is the one the export and `guestsync.rs` already take, and the ISA gives the store no way to change it: the
//! store is a T# with Write compression (RDNA2 ISA Table 45, bit 212) and Compression Enable (bit 213) clear, so it writes plain
//! texels and no metadata; the guest's HTILE is the HTILE the export saw (`check_htile_store` proved no fill or refill was owed).
//! A fill of the HTILE made after the store is still applied after the import by `meta_clear`, in the console's order.
//!
//! A lend is used only while nothing wrote the HTILE bytes since, in EVERY frame it is carried (`carry_lends`, at each frame
//! start, before the ledger of the frame that ended goes): the write homes of the frame that ended hold no write over the HTILE
//! newer than the lend's stamp (a lend carried from an earlier frame: none at all), no skipped writer is over it, the frame-start
//! facts name no unknown writer, no refused or skipped command range over it and no changed 64 KiB block of the save under it
//! (a CPU or DMA write); the same checks run again at the bind inside a frame (`lend_matches`). The colour image that took the
//! plane must still be the image at the base (same `VkImage`, same layer count and one level, the lent image's own sample count), and the new bind's
//! layout must match the lent image's (`DepthLayout::check_rebind`: the whole `Htile`: base, stride, pipe alignment, stencil
//! flag). Any other case leaves the lend unused, and the earlier route runs and refuses by its own name.
//! A fully resident sparse lend also retains its registration across a clean boundary. The map feed follows all of its
//! incarnations and drops the lend before remapping any of them. Pending work still blocks a sparse import.
//!
//! Which planes are lent. The export (`depth_plane_to_colour`) takes a depth image of any layer count and of one sample or of 2, 4 or 8
//! (every level of the depth plane goes to the same level of the colour image, one copy region per level, `level_plane_regions`; the
//! stencil plane, of one level, goes to its own 8-bit colour image with one layer per depth layer, and the lent image keeps its
//! stencil aspect, every layer, which the bind copies the 8-bit bytes back into), D16, D32 and D32S8. Of those, the HTILE-backed images are lent.
//! A plane HTILE tiles (`stencil_tiled`, TILE_STENCIL_DISABLE clear) is lent too (`StencilLend`): its bytes are a plane of memory of their own
//! whether HTILE tiles it or not (Mesa `ac_init_gfx9_ds_surface`, used for GFX10 and GFX10.3: `db_stencil_base = va + stencil_offset`
//! and the stencil `SW_MODE` are set apart from `htile_stencil_disabled`, which only adds the plane's state to the HTILE:
//! `S_02803C_TILE_STENCIL_DISABLE`), so the same proof holds as for the depth plane (no writer of the HTILE or of the stencil plane's
//! memory since the lend, in every frame it is carried), and the bind drops the 8-bit copy, no one having written it, keeping the lent
//! image's own stencil aspect. A plain plane (no HTILE) is NOT lent, on purpose: it has no metadata the colour image cannot hold, so
//! `PlaneLayout::colour_source` proves its storage again (`is_plain`) and the bind makes its image from the colour bytes as before:
//! keeping a second image for it would cost memory for no result. Multisampled planes (`plane_msaa.rs`, fourth pass): Vulkan gives the buffer
//! copies a one-sample image only (VUID-vkCmdCopyImageToBuffer-srcImage-00188), so the samples move image to image, sample for sample: one
//! `vkCmdCopyImage` where `VK_KHR_maintenance8` is enabled, else a full-screen pass at sample rate (or one draw a sample) that fetches sample `i`
//! of the source and writes sample `i` of the destination, where that is exact; the compute pass the first text named is not built (a depth
//! format has no storage-image feature, so the import has none, and the export's pass serves every device the compute pass would). A multisampled
//! colour image is the image at the base while its sample count is the lent image's own (`lend_matches`). A depth image of several levels is
//! exported but never lent or bound back (a depth bind names one level and an HTILE layout has one level, `Htile` check in `depth_layout.rs`),
//! so the later bind of a one-level target over its colour image keeps the reshape rule's named refusal.
//!
//! Cost per frame. CPU: with no lend, one `is_empty` per depth bind, per frame start and per retire. With one: per bind a map
//! lookup, a homes walk of the HTILE range and a layout compare; per frame start one homes walk, one range-set lookup and one
//! block lookup per lend. GPU: none of its own (the copies are the export's and the import's, which exist today).
//! Memory. A lend keeps the depth image the export would have buried: width x height x layers x texel bytes of the depth aspect
//! (8 MiB for 1920x1080 D32 one layer; 1024x1024x80 D32 is 320 MiB), plus 1 byte a texel for a stencil aspect, plus its HTILE
//! (nothing: the metadata is guest memory, not an image). It is freed at the earliest point the engine can prove the lend dead:
//! the bind takes it back (it is the surface's image again, nothing extra is kept), the colour image of the plane is retired
//! (`drop_lend_of_colour`, from `retire`, at once, not at the next frame start), a write over the HTILE or an unknown writer is
//! recorded at the next frame start (`carry_lends`) or a bind that finds it dead (`lend_matches` false then the sweep), and the
//! game gives its memory back (`drop_lends_meeting`). A buried image is freed by the graveyard when no call that used it runs.
use crate::gpu::native_frame::images::*;

/// A depth image lent to the colour image `colour` that holds its plane.
pub(in crate::gpu::native_frame::images) struct Lent {
    depth: Entry,
    colour: vk::Image,
    /// The newest write stamp over the HTILE range at the lend (or at the frame start that carried it: none), the baseline
    /// every later bind and carry compares against in the frame of the ledger it was read from.
    htile_stamp: Option<u64>,
    /// The stencil copy retained for a tiled stencil lend or for a fully resident sparse depth/stencil pair.
    stencil: Option<StencilLend>,
}

/// The 8-bit colour image of a lent depth image's stencil plane. The plane is a plane of memory of its own with its
/// own base and swizzle mode whether HTILE tiles it or not (Mesa `ac_init_gfx9_ds_surface`, GFX10 and GFX10.3: `db_stencil_base =
/// va + stencil_offset` and `SW_MODE = stencil_swizzle_mode` are set before and whatever `htile_stencil_disabled` is; the field only
/// adds the plane's state to the HTILE, `S_02803C_TILE_STENCIL_DISABLE`), so it is lent like the depth plane: the lent image keeps
/// the true stencil aspect. The bind drops the tiled copy and imports the ordinary stencil copy through the existing plane path.
#[derive(Clone, Copy)]
pub(in crate::gpu::native_frame::images) struct StencilLend {
    pub(in crate::gpu::native_frame::images) base: u64,
    pub(in crate::gpu::native_frame::images) image: vk::Image,
    range: GuestRange,
    stamp: Option<u64>,
}

/// The lent depth images by base, and the ones a bind has taken back and not finished with.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Lends {
    lent: HashMap<u64, Lent>,
    taken: HashMap<u64, (vk::Image, Option<u64>, Option<StencilLend>)>,
}

impl Lends {
    #[inline(always)]
    pub(in crate::gpu::native_frame::images) fn is_empty(&self) -> bool {
        self.lent.is_empty() && self.taken.is_empty()
    }

    pub(in crate::gpu::native_frame::images) fn len(&self) -> usize {
        self.lent.len()
    }

    pub(in crate::gpu::native_frame::images) fn entries(&mut self) -> Vec<Entry> {
        self.taken.clear();
        self.lent.drain().map(|(_, l)| l.depth).collect()
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Both incarnations must already own all of their sparse pages. The binder follows
    /// them separately by id, including the DB metadata range (sparse/attempt.rs).
    /// A changed mapping ends the lend before either image can be used again.
    fn resident_lend_plane(&self, entry: &Entry) -> bool {
        let Some(id) = entry.sparse else { return false };
        let Some(record) = self.sparse.record(id) else { return false };
        record.image == entry.image && record.levels == 1 && record.layers == entry.layers
            && !record.units.is_empty() && record.resident_count() == record.units.len()
            && entry.device_value.is_empty() && entry.dense.is_none()
    }

    fn sparse_plane_pair(&self, base: u64, d: &Entry, colour: &Entry) -> bool {
        let depth = vk::ImageAspectFlags::DEPTH;
        let combined = depth | vk::ImageAspectFlags::STENCIL;
        let supported = match d.format {
            vk::Format::D32_SFLOAT => d.aspect == depth && d.stencil.is_none(),
            vk::Format::D32_SFLOAT_S8_UINT => d.aspect == combined && !d.stencil_tiled,
            _ => false,
        };
        supported && d.samples == 1 && d.levels == 1
            && colour.made == Made::Texture && colour.format == vk::Format::R32_SFLOAT
            && colour.aspect == vk::ImageAspectFlags::COLOR && !colour.compressed()
            && (colour.width, colour.height, colour.layers, colour.samples, colour.levels, colour.sw_mode)
                == (d.width, d.height, d.layers, d.samples, d.levels, d.sw_mode)
            && d.range.is_some_and(|(b, len)| b == base && len != 0) && d.range == colour.range
            && d.slice.is_some() && d.slice == colour.slice && d.sparse != colour.sparse
            && self.resident_lend_plane(d) && self.resident_lend_plane(colour)
    }

    /// Sparse depth and stencil are registered together. Keep the exact ordinary stencil copy as well as the depth copy.
    fn sparse_stencil_lend(&self, depth: &Entry) -> Option<StencilLend> {
        let plane = depth.depth_layout?.stencil?;
        let range = plane.range();
        let id = depth.sparse?;
        let registered = self.sparse.record(id)?.stencil.as_deref()?;
        let copy = self.active.surfaces.get(&range.base)?;
        if depth.stencil != Some((range.base, range.len))
            || registered.layout.elem_log2 != 0
            || plane.check_map_layout(DsPlane::Stencil, registered.base, &registered.layout, 1, depth.layers).is_err()
            || copy.made != Made::Texture || copy.format != vk::Format::R8_UINT
            || copy.aspect != vk::ImageAspectFlags::COLOR || copy.layers != depth.layers
            || copy.sparse == Some(id) || !self.resident_lend_plane(copy)
            || plane.colour_source(DsPlane::Stencil, range.base, copy).is_err()
        {
            return None;
        }
        let stamp = self.contents.ledger.homes.newest_stamp(range.base, range.base.saturating_add(range.len));
        Some(StencilLend { base: range.base, image: copy.image, range, stamp })
    }

    /// The export is done: the depth image `old`, whose plane the colour image now at `base` holds, is lent (kept, out of the store)
    /// when HTILE backs it, else buried as before.
    pub(in crate::gpu::native_frame::images) fn lend_depth(&mut self, base: u64, old: Entry) {
        let colour = self.active.surfaces.get(&base).map(|e| e.image);
        let htile = old.depth_layout.and_then(|d| d.htile_range());
        let (Some(colour), Some(htile)) = (colour, htile) else {
            self.bury(old);
            return;
        };
        let sparse = old.sparse.is_some();
        let mut stencil = None;
        let allowed = old.made == Made::Depth && (!sparse || {
            self.sparse_plane_pair(base, &old, &self.active.surfaces[&base]) && {
                if old.aspect.contains(vk::ImageAspectFlags::STENCIL) {
                    stencil = self.sparse_stencil_lend(&old);
                    stencil.is_some()
                } else {
                    true
                }
            }
        });
        if sparse && self.contents.ledger.log_on {
            self.contents.ledger.log_removal(base, format!("sparse depth export: pair eligible {allowed}, HTILE {:#x}+{:#x}", htile.base, htile.len));
        }
        if !allowed {
            self.bury(old);
            return;
        }
        let htile_stamp = self.contents.ledger.homes.newest_stamp(htile.base, htile.base.saturating_add(htile.len));
        let lent = Lent { depth: old, colour, htile_stamp, stencil };
        self.depth_bindings.lent.taken.remove(&base);
        if let Some(previous) = self.depth_bindings.lent.lent.insert(base, lent) {
            self.bury(previous.depth);
        }
    }

    /// Whether the depth bind `t` (layout `proof`) over the written colour image `colour` at `base` can take the lent depth image
    /// back: see the module text. Pure reads of the lend, the ledger's homes and the layout.
    pub(in crate::gpu::native_frame::images) fn lend_matches(&self, t: &TargetSpec, proof: DepthLayout, base: u64, colour: &Entry) -> bool {
        if self.depth_bindings.lent.lent.is_empty() {
            return false;
        }
        let Some(l) = self.depth_bindings.lent.lent.get(&base) else { return false };
        let d = &l.depth;
        if l.colour != colour.image || colour.layers != d.layers || colour.levels != d.levels || colour.samples != d.samples
            || colour.compressed() || colour.stale
        {
            return false;
        }
        if d.made != Made::Depth || (d.format, d.width, d.height, d.samples) != (t.format, t.width, t.height, t.samples)
            || d.aspect.contains(vk::ImageAspectFlags::STENCIL) != t.stencil
        {
            return false;
        }
        let Some(held) = d.depth_layout else { return false };
        if held.check_rebind(proof).is_err() {
            return false;
        }
        if d.sparse.is_some() && t.stencil && !l.stencil.is_some_and(|s| self.stencil_lend_is_current(s)) {
            return false;
        }
        let Some(meta) = held.htile_range() else { return false };
        let end = meta.base.saturating_add(meta.len);
        let homes = &self.contents.ledger.homes;
        if homes.has_skipped_writer(meta.base, end) {
            return false;
        }
        // The write homes are of one frame, and `carry_lends` gives each carried lend the baseline of the frame it enters (no
        // write yet), so in every frame any recorded write over the HTILE bytes since the baseline changes the stamp.
        homes.newest_stamp(meta.base, end) == l.htile_stamp
    }

    /// A DB bind can precede the next texture fetch that drains pending maps.
    /// Ask at preflight under the image-store lock. The subsequent take uses
    /// that decision and the same entries, without sampling the queue again.
    pub(in crate::gpu::native_frame::images) fn depth_import_matches(&self, t: &TargetSpec, proof: DepthLayout, base: u64, colour: &Entry) -> bool {
        self.lend_matches(t, proof, base, colour)
            && !(colour.sparse.is_some() && self.sparse.pending.as_ref().is_some_and(|maps| maps.waiting())
                && self.depth_bindings.lent.lent.get(&base).is_some_and(|l| l.depth.sparse.is_some()))
    }

    /// The depth image stays registered with the sparse feed while it is out
    /// of the active store. No remap can silently bypass that image and later
    /// restore it. Drop it even if the subsequent transfer fails.
    pub(in crate::gpu::native_frame::images) fn invalidate_remapped_lends(
        &mut self, events: &[sparse::MapEvent], changes: &[sparse::feed::ImageChange],
    ) {
        if self.depth_bindings.lent.is_empty() {
            return;
        }
        let dead: Vec<_> = self.depth_bindings.lent.lent.iter().filter_map(|(&base, l)| {
            let id = l.depth.sparse?;
            let changed = changes.iter().any(|c| c.id == id || c.image == l.colour
                || l.stencil.is_some_and(|s| c.image == s.image))
                || events.iter().any(|m| l.depth.backing_ranges()
                    .any(|(b, len)| m.start < b.saturating_add(len) && b < m.end));
            changed.then_some(base)
        }).collect();
        self.drop_lends(&dead);
    }

    /// Whether the depth image `e` of a plane can be lent when its plane is exported: HTILE backs it (see `lend_depth`).
    pub(in crate::gpu::native_frame::images) fn lendable(&self, e: &Entry) -> bool {
        e.made == Made::Depth && e.sparse.is_none() && e.depth_layout.is_some_and(|d| d.htile_range().is_some())
    }

    /// The export gave the depth plane at `base` and its HTILE-tiled stencil plane at `sbase` (range `range`) to colour images and
    /// lent the depth image: the stencil plane's colour image is recorded with the lend. Cost: one map lookup and one homes walk.
    pub(in crate::gpu::native_frame::images) fn lend_stencil(&mut self, base: u64, sbase: u64, range: GuestRange) {
        let Some(image) = self.active.surfaces.get(&sbase).map(|e| e.image) else { return };
        let stamp = self.contents.ledger.homes.newest_stamp(range.base, range.base.saturating_add(range.len));
        if let Some(l) = self.depth_bindings.lent.lent.get_mut(&base) {
            l.stencil = Some(StencilLend { base: sbase, image, range, stamp });
        }
    }

    /// Whether the depth bind `t` finds the lent image's HTILE-tiled stencil plane as the export left it: the colour image of the
    /// plane is the image at its base, and no writer met its memory since (the write homes of the frame, as `lend_matches` reads the
    /// HTILE's). Then the stencil aspect of the lent image is the plane's truth and the colour copy is dropped, not copied back.
    /// Pure reads; one map lookup and one homes walk, only for a bind of a tiled stencil plane.
    pub(in crate::gpu::native_frame::images) fn lend_stencil_matches(&self, t: &TargetSpec) -> bool {
        if !t.stencil_tiled || self.depth_bindings.lent.lent.is_empty() {
            return false;
        }
        let Some(s) = self.depth_bindings.lent.lent.get(&t.base).and_then(|l| l.stencil) else { return false };
        s.base == t.stencil_base && self.stencil_lend_is_current(s)
    }

    fn stencil_lend_is_current(&self, s: StencilLend) -> bool {
        if self.active.surfaces.get(&s.base).is_none_or(|e| e.image != s.image || e.compressed()) {
            return false;
        }
        let end = s.range.base.saturating_add(s.range.len);
        let homes = &self.contents.ledger.homes;
        !homes.has_skipped_writer(s.range.base, end) && homes.newest_stamp(s.range.base, end) == s.stamp
    }

    /// The bind takes the lent image at `base` back as the image of the store (the colour image `colour` was taken out for the
    /// import). Cost: one map remove and one index refresh.
    pub(in crate::gpu::native_frame::images) fn restore_lent(&mut self, base: u64) -> bool {
        let Some(l) = self.depth_bindings.lent.lent.remove(&base) else { return false };
        self.depth_bindings.lent.taken.insert(base, (l.colour, l.htile_stamp, l.stencil));
        self.surf_insert(base, l.depth);
        self.link_overlaps(base);
        true
    }

    /// A bind that took the lent image back did not finish: the image is lent again (the colour image goes back into the store).
    pub(in crate::gpu::native_frame::images) fn relend(&mut self, base: u64) -> bool {
        let Some((colour, htile_stamp, stencil)) = self.depth_bindings.lent.taken.remove(&base) else { return false };
        let Some(depth) = self.surf_remove(&base) else { return false };
        self.depth_bindings.lent.lent.insert(base, Lent { depth, colour, htile_stamp, stencil });
        true
    }

    /// The bind finished: the image is the store's.
    pub(in crate::gpu::native_frame::images) fn lend_done(&mut self, base: u64) {
        if !self.depth_bindings.lent.taken.is_empty() {
            self.depth_bindings.lent.taken.remove(&base);
        }
    }

    /// A lend whose colour image is no longer the image at its base is buried. Once per frame start; one `is_empty` with no lend.
    pub(in crate::gpu::native_frame::images) fn sweep_lends(&mut self) {
        if self.depth_bindings.lent.is_empty() {
            return;
        }
        self.depth_bindings.lent.taken.clear();
        let gone: Vec<u64> = self.depth_bindings.lent.lent.iter()
            .filter(|(b, l)| self.active.surfaces.get(b).is_none_or(|e| e.image != l.colour)).map(|(b, _)| *b).collect();
        self.drop_lends(&gone);
    }

    /// Each frame start (`begin_frame`, before the frame that ended loses its write homes): a lend is carried into the new frame
    /// only if no writer met its HTILE bytes in the frame that ended or in the gap before this frame (see the module text). The
    /// survivors take the new frame's baseline (no write over the HTILE yet). One `is_empty` with no lend.
    pub(in crate::gpu::native_frame::images) fn carry_lends(&mut self, f: &FrameStart) {
        self.sweep_lends();
        if self.depth_bindings.lent.is_empty() {
            return;
        }
        let homes = &self.contents.ledger.homes;
        let dead: Vec<u64> = self.depth_bindings.lent.lent.iter().filter(|(base, l)| {
            let Some(meta) = l.depth.depth_layout.and_then(|d| d.htile_range()) else { return true };
            let end = meta.base.saturating_add(meta.len);
            // A clean frame boundary does not change the registered sparse incarnations.
            // Any map work that does change them invalidates the lend before applying the work.
            let sparse_contents_changed = l.depth.sparse.is_some() && (
                f.prev.surfaces.contains(*base)
                || l.depth.range.is_none_or(|(b, len)| {
                    f.prev.ranges.overlaps(b, b.saturating_add(len)) || ledger::meets_block(&f.changed, b, len)
                })
                || l.stencil.is_some_and(|s| {
                    f.prev.surfaces.contains(&s.base)
                        || self.active.surfaces.get(&s.base).is_none_or(|e| e.image != s.image || e.compressed())
                }));
            sparse_contents_changed || f.prev.unknown_writer
                || f.prev.ranges.overlaps(meta.base, end)
                || ledger::meets_block(&f.changed, meta.base, meta.len)
                || homes.has_skipped_writer(meta.base, end)
                || homes.newest_stamp(meta.base, end) != l.htile_stamp
                || l.stencil.is_some_and(|s| {
                    let send = s.range.base.saturating_add(s.range.len);
                    f.prev.ranges.overlaps(s.range.base, send)
                        || ledger::meets_block(&f.changed, s.range.base, s.range.len)
                        || homes.has_skipped_writer(s.range.base, send)
                        || homes.newest_stamp(s.range.base, send) != s.stamp
                })
        }).map(|(b, _)| *b).collect();
        self.drop_lends(&dead);
        for l in self.depth_bindings.lent.lent.values_mut() {
            l.htile_stamp = None;
            if let Some(s) = &mut l.stencil {
                s.stamp = None;
            }
        }
    }

    /// The colour image `image` that held the plane at `base` is retired: the lent depth image can never be taken back, so it is
    /// buried now (the earliest proven point), not at the next frame start. One `is_empty` with no lend.
    pub(in crate::gpu::native_frame::images) fn drop_lend_of_colour(&mut self, base: u64, image: vk::Image) {
        if self.depth_bindings.lent.is_empty() {
            return;
        }
        if self.depth_bindings.lent.lent.get(&base).is_some_and(|l| l.colour == image) {
            self.drop_lends(&[base]);
        }
    }

    /// The bytes of the depth aspects (and stencil) the lent images keep: the memory cost of the lends, for the report and the tests.
    pub(in crate::gpu::native_frame::images) fn lent_bytes(&self) -> u64 {
        self.depth_bindings.lent.lent.values().map(|l| {
            let d = &l.depth;
            let texel = |a| format_table::aspect_bytes(d.format, a).map_or(0, u64::from);
            let per = texel(vk::ImageAspectFlags::DEPTH) + if d.aspect.contains(vk::ImageAspectFlags::STENCIL) { texel(vk::ImageAspectFlags::STENCIL) } else { 0 };
            (0..d.levels).map(|k| u64::from((d.width >> k).max(1)) * u64::from((d.height >> k).max(1))).sum::<u64>() * u64::from(d.layers) * per
        }).sum()
    }

    /// Buries the lent images at `bases`.
    pub(in crate::gpu::native_frame::images) fn drop_lends(&mut self, bases: &[u64]) {
        for b in bases {
            if let Some(l) = self.depth_bindings.lent.lent.remove(b) {
                self.bury(l.depth);
            }
        }
    }

    /// Buries every lent image: bytes of unknown writers may have reached the HTILE.
    pub(in crate::gpu::native_frame::images) fn drop_all_lends(&mut self) {
        if self.depth_bindings.lent.lent.is_empty() {
            return;
        }
        let all: Vec<u64> = self.depth_bindings.lent.lent.keys().copied().collect();
        self.drop_lends(&all);
    }

    /// Buries the lent images whose memory meets `gone` (sorted, joined): the game gave the memory back.
    pub(in crate::gpu::native_frame::images) fn drop_lends_meeting(&mut self, meets: &dyn Fn(Option<(u64, u64)>) -> bool) {
        if self.depth_bindings.lent.lent.is_empty() {
            return;
        }
        let bases: Vec<u64> = self.depth_bindings.lent.lent.iter().filter(|(_, l)| l.depth.backing_ranges().any(|r| meets(Some(r)))).map(|(b, _)| *b).collect();
        self.drop_lends(&bases);
    }
}
