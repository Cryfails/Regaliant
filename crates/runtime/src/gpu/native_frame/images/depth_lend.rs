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
//! A lend is used only while nothing the engine recorded wrote the HTILE bytes since (the write-homes stamp of its range is
//! unchanged within the frame, and no skipped writer is over it), the colour image that took the plane is still the image at the
//! base (same `VkImage`, same layer count), and the new bind's layout matches the lent image's (`DepthLayout::check_rebind`: the
//! whole `Htile`: base, stride, pipe alignment, stencil flag). Any other case leaves the lend unused, and the earlier route runs and
//! refuses by its own name. Only HTILE-backed depth images are lent: a plain plane's import already works and is left as it was.
//! Cost: with no lend, one `is_empty` per depth bind and per frame start. With one, a map lookup and a range lookup per bind; no
//! GPU work of its own (the copies are the export's and the import's, which exist today).
use crate::gpu::native_frame::images::*;

/// A depth image lent to the colour image `colour` that holds its plane.
pub(in crate::gpu::native_frame::images) struct Lent {
    depth: Entry,
    colour: vk::Image,
    frame: u64,
    htile_stamp: Option<u64>,
}

/// The lent depth images by base, and the ones a bind has taken back and not finished with.
#[derive(Default)]
pub(in crate::gpu::native_frame::images) struct Lends {
    lent: HashMap<u64, Lent>,
    taken: HashMap<u64, (vk::Image, u64, Option<u64>)>,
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
    /// The export is done: the depth image `old`, whose plane the colour image now at `base` holds, is lent (kept, out of the store)
    /// when HTILE backs it, else buried as before.
    pub(in crate::gpu::native_frame::images) fn lend_depth(&mut self, base: u64, old: Entry) {
        let colour = self.active.surfaces.get(&base).map(|e| e.image);
        let htile = old.depth_layout.and_then(|d| d.htile_range());
        let (Some(colour), Some(htile)) = (colour, htile) else {
            self.bury(old);
            return;
        };
        if old.sparse.is_some() || old.made != Made::Depth {
            self.bury(old);
            return;
        }
        let htile_stamp = self.contents.ledger.homes.newest_stamp(htile.base, htile.base.saturating_add(htile.len));
        let lent = Lent { depth: old, colour, frame: self.contents.frame_no, htile_stamp };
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
        if l.colour != colour.image || colour.layers != d.layers || colour.levels != 1 || colour.samples != 1 {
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
        let Some(meta) = held.htile_range() else { return false };
        let end = meta.base.saturating_add(meta.len);
        let homes = &self.contents.ledger.homes;
        if homes.has_skipped_writer(meta.base, end) {
            return false;
        }
        // The write homes are of one frame: within it, any recorded write over the HTILE bytes since the lend changes the stamp. A
        // lend of an earlier frame is carried by `touch` as every carried depth image is.
        !(l.frame == self.contents.frame_no && homes.newest_stamp(meta.base, end) != l.htile_stamp)
    }

    /// The bind takes the lent image at `base` back as the image of the store (the colour image `colour` was taken out for the
    /// import). Cost: one map remove and one index refresh.
    pub(in crate::gpu::native_frame::images) fn restore_lent(&mut self, base: u64) -> bool {
        let Some(l) = self.depth_bindings.lent.lent.remove(&base) else { return false };
        self.depth_bindings.lent.taken.insert(base, (l.colour, l.frame, l.htile_stamp));
        self.surf_insert(base, l.depth);
        self.link_overlaps(base);
        true
    }

    /// A bind that took the lent image back did not finish: the image is lent again (the colour image goes back into the store).
    pub(in crate::gpu::native_frame::images) fn relend(&mut self, base: u64) -> bool {
        let Some((colour, frame, htile_stamp)) = self.depth_bindings.lent.taken.remove(&base) else { return false };
        let Some(depth) = self.surf_remove(&base) else { return false };
        self.depth_bindings.lent.lent.insert(base, Lent { depth, colour, frame, htile_stamp });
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
