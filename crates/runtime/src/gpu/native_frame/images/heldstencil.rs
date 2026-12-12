//! The stencil plane of a depth image that nothing ever wrote ("never held", fixlive6c), and the arena's bytes that are its contents.
//!
//! A depth image's stencil plane is memory of its own (`Entry::stencil`: its base, its swizzle mode), one byte a texel, and the image holds it as
//! its STENCIL aspect. Vulkan, "Memory Aliasing" and "Copying Data Between Buffers and Images": the aspect holds what a write through the image
//! (a draw, a clear) or an explicit copy put there, and nothing else; where nothing wrote it, the bytes of the memory are the memory's, and the
//! copy that gives them to the image is the engine's. Vulkan, "Buffer and Image Addressing": the stencil aspect of a depth/stencil format is an
//! 8-bit unsigned integer, tightly packed in a copy to or from a buffer, so a buffer-to-image copy of the plane's bytes (detiled the way the
//! plane's own swizzle mode says) is the standard copy, as for every other plane.
//!
//! The plane's write ledger. There is no ledger of planes of its own, and none is needed: a draw that may write the stencil aspect
//! (`DB_DEPTH_CONTROL` stencil write, or a stencil clear) is recorded as a row of the depth image whether or not it writes depth
//! (`draw.rs`, `mark_depth_cover` with the aspects; a stencil-only write is `record_plane_cover`), a refused or skipped writer is a refused row
//! (`refused_write_levels`) and a taint, and every write over the plane's memory that is not the image's is a write the arena knows
//! (`Arena::gpu_written`, the homes table of skipped writers, the voided ranges). A depth row is therefore a possible stencil write, and the plane
//! is never held exactly when the image has no row at all (attempted, recorded, refused or dropped, this frame or the book of earlier ones,
//! `written_level_mask`), no clear of the aspect put a byte there (`stencil_fill`), no writer of unknown extent may have reached it
//! (`incomplete`), no skipped writer or voided write is over its memory, and the plane is plain (`PlaneLayout::is_plain`: no HTILE carries it).
//!
//! * A buffer reader of the plane's memory (`guestsync.rs`, `auxiliary_meeting`) is not refused `image_guest_depth_unserved` for a plane that is
//!   never held: the arena's bytes are the memory's. A plane the image may have written keeps the refusal (no route copies the aspect back).
//! * A texture read of the plane (a T# at the plane's base, `check_stencil_read`) that is refused `image_plane_buffer_write` (a buffer write over
//!   the plane's memory is not in the image) is served: the arena's bytes are detiled (the device kernel for memory the GPU wrote, the CPU for
//!   the rest, `refill_record`, the recording the cell refill shares) and copied into the STENCIL aspect, and the image notes the write stamp it
//!   holds the memory's bytes as of (`Entry::stencil_served`), so a buffer write newer than that is a new refusal and a new serve.
//!
//! Cost. A buffer reader: one range lookup in the auxiliary index and, for a stencil range it meets, one row lookup of the owner. A served read:
//! one detile dispatch or CPU detile and one copy of the plane (about three times its bytes on the device, one time on the CPU route), once per
//! buffer write that came after the last copy. A read that passes its check: nothing.

use super::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Whether the stencil plane of the depth image `e` held at `base` holds nothing the engine wrote and no skipped writer may have changed in the
    /// memory, so the arena's bytes are the plane's contents. See the module text for the ledger. Pure; cost: one `written_level_mask` and two range
    /// lookups.
    pub(in crate::gpu::native_frame::images) fn stencil_never_held(&self, base: u64, e: &Entry) -> bool {
        let Some((lo, len)) = e.stencil else { return false };
        let hi = lo.saturating_add(len);
        e.aspect.contains(vk::ImageAspectFlags::STENCIL)
            && e.samples == 1
            && !e.stencil_tiled
            && e.stencil_fill.is_none()
            && !e.incomplete
            && e.checked_plane(DsPlane::Stencil, e.image, (0, 1), (0, e.layers)).is_ok_and(|p| p.is_plain())
            && self.written_level_mask(base) == 0
            && !self.contents.ledger.homes.has_skipped_writer(lo, hi)
            && !self.refills.voided.overlaps(lo, hi)
    }

    /// The plane's layout and its memory, when the arena's bytes of it can be given to the image: the plane is never held, its layout exists and
    /// is the image's (`slice_size` of each layer fills the plane's range), and the memory is resident, no save hole, and no other image holds newer
    /// bytes of it (`two_homes`). Engine-side and arena facts only (the survey and the act agree). Pure.
    pub(in crate::gpu::native_frame::images) fn stencil_serve_plan(&self, arena: &dyn Arena, base: u64) -> Option<(NativeLayout, u64, u64)> {
        let e = self.active.surfaces.get(&base)?;
        if !self.stencil_never_held(base, e) {
            return None;
        }
        let (lo, len) = e.stencil?;
        let plane = e.checked_plane(DsPlane::Stencil, e.image, (0, 1), (0, e.layers)).ok()?;
        let layout = plane.native_layout().ok()?;
        if layout.msaa.is_some() || layout.thick.is_some() || layout.slice_size.checked_mul(u64::from(e.layers)) != Some(len) || layout.mips.len() as u32 != e.levels {
            return None;
        }
        let range = GuestRange { base: lo, len };
        if arena.non_resident(range) || arena.save_hole(range).is_some() || self.two_homes(arena, base, lo, lo + len) {
            return None;
        }
        Some((layout, lo, len))
    }

    /// Whether `serve_never_held_stencil` would serve the stencil plane of the depth image at `base` (a texture read refused
    /// `image_plane_buffer_write` is not refused then). Pure; the survey asks it.
    pub(in crate::gpu::native_frame::images) fn serves_never_held_stencil(&self, arena: &dyn Arena, base: u64) -> bool {
        self.stencil_serve_plan(arena, base).is_some()
    }

    /// The arena's bytes of the never-held stencil plane of the depth image at `base` are copied into its STENCIL aspect, before the command that
    /// reads the plane. Ok(true): served (the caller checks again). Ok(false): not this case, nothing done. Err: the copy could not be made, by the
    /// refill's own name (`image_gpu_detile_unavailable`, `image_memory_write_not_applied`, a recording failure); nothing is marked.
    pub(in crate::gpu::native_frame::images) fn serve_never_held_stencil(&mut self, io: &mut Io<'_>, base: u64) -> Result<bool, &'static str> {
        let Some((layout, plane_base, _)) = self.stencil_serve_plan(io.arena, base) else { return Ok(false) };
        let (image, aspect, layers) = {
            let e = &self.active.surfaces[&base];
            (e.image, e.aspect, e.layers)
        };
        let slice = layout.slice_size;
        let mut device: Vec<DeviceLayer> = Vec::new();
        let (mut staging, mut cpu_regions): (Vec<u8>, Vec<Region>) = (Vec::new(), Vec::new());
        for layer in 0..layers {
            let abs = GuestRange { base: plane_base + u64::from(layer) * slice, len: slice };
            if io.arena.gpu_written(abs) {
                if !crate::gpu::native_frame::gpudetile::available() {
                    return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
                }
                device.push(device_layer(io.arena, plane_base, &layout, None, layer)?);
            } else {
                let mut names = BTreeSet::new();
                let done = upload_layers_from(layer, plane_base, layer + 1, &layout, None, io.arena, &mut names, &mut staging, &mut cpu_regions);
                if !done.contains(&layer) {
                    // The reasons the bytes could not be read are the holes of this use (as the cell refill names them).
                    for n in names {
                        io.holes.hole(Hole { name: n, addr: plane_base, at: None, area: None, detail: None, span: None });
                    }
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
            }
        }
        let bytes = self.refill_record(io, base, image, aspect, vk::ImageAspectFlags::STENCIL, device, staging, cpu_regions)?;
        let stamp = crate::gpu::native_frame::issue::arena::write_stamp();
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            e.stencil_served = Some(stamp);
        }
        self.refills.refill.stencil.remove(&plane_base);
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        Ok(true)
    }
}
