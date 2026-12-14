//! The stencil plane of a depth image that nothing ever wrote ("never held", fixlive6c), and the arena's bytes that are its contents.
//!
//! A depth image's stencil plane is memory of its own (`Entry::stencil`: its base, its swizzle mode), one byte a texel, and the image holds it as
//! its STENCIL aspect. Vulkan, "Memory Aliasing" and "Copying Data Between Buffers and Images": the aspect holds what a write through the image
//! (a draw, a clear) or an explicit copy put there, and nothing else; where nothing wrote it, the bytes of the memory are the memory's, and the
//! copy that gives them to the image is the engine's. Vulkan, "Buffer and Image Addressing": the stencil aspect of a depth/stencil format is an
//! 8-bit unsigned integer, tightly packed in a copy to or from a buffer, so a buffer-to-image copy of the plane's bytes (detiled the way the
//! plane's own swizzle mode says) is the standard copy, as for every other plane.
//!
//! The plane's write ledger, per aspect (fixlive6d). The depth image's ledger keeps a stencil record beside its rows (`Ledger::stencil`, the book
//! `Contents::stencil_levels`, `NativeImages::stencil_level_mask`): a row is a stencil row unless the one caller that knows the aspects says the
//! write is depth only (`Ledger::depth_only_of`). Those callers are the draw's own decision, `DsRegs::facts` (`gpu/direct/part.rs`: DB_DEPTH_CONTROL
//! STENCIL_ENABLE, a nonzero stencil write mask, a stencil op other than KEEP; DB_RENDER_CONTROL STENCIL_CLEAR_ENABLE, Mesa `gfx103.json`): the
//! recorded cover of a draw (`mark_depth_cover` with its aspects), a refused or skipped depth writer (`refused_depth_levels`) and the bind's attempt of a
//! draw that writes no stencil. Every other row (a texture write, a copy, a refused write of an unknown aspect set, a clear region of a depth bind) is a
//! stencil row too, the conservative side. The plane of a depth image is therefore never held when no write that may reach its STENCIL aspect has a
//! row (attempted, recorded, refused or dropped, this frame or the book of earlier ones), no clear of the aspect put a byte there (`stencil_fill`), no
//! writer of unknown extent may have reached it (`incomplete`), and no skipped writer or voided write is over its memory (`stencil_unwritten`): a depth
//! draw that never touches the stencil aspect leaves the plane the arena's, as a stencil-only image the draw never wrote would be.
//!
//! * A buffer reader of the plane's memory (`guestsync.rs`, `auxiliary_meeting`) is not refused `image_guest_depth_unserved` for a plane nothing
//!   wrote, whatever carries it (HTILE or not) and however many samples it has: a buffer read has no metadata (RDNA2 ISA, Table "Buffer Resource
//!   Descriptor": no compression or metadata field), so it reads the memory as stored, and the arena's bytes are the memory's. A plane the image may have
//!   written keeps the refusal (no route copies the aspect back).
//! * A texture read of the plane (a T# at the plane's base, `check_stencil_read`) that is refused `image_plane_buffer_write` (a buffer write over the
//!   plane's memory is not in the image) is served by the plane's route (`StencilServe`), and the image notes the write stamp it holds the memory's bytes
//!   as of (`Entry::stencil_served`), so a buffer write newer than that is a new refusal and a new serve:
//!   - `Plain` (one sample, no HTILE; fixlive6c): the arena's bytes are detiled (the device kernel for memory the GPU wrote, the CPU for the rest,
//!     `refill_record`) and copied into the STENCIL aspect (`vkCmdCopyBufferToImage`, aspect STENCIL, Vulkan "Buffer and Image Addressing": S8_UINT).
//!   - `Tiled` (one sample, one level, HTILE carries the plane): the same copy, only where every layer is known expanded (`stencil_meta.rs`: the tile
//!     words said smem 3, "uncompressed", Mesa `ac_descriptors.h`; no write since changed them). A layer not known expanded keeps the refusal: smem 0 reads
//!     DB_STENCIL_CLEAR (no held text says what a texture read of such a tile gives), smem 1 or 2 is an AMD compression no source defines (decoding it
//!     would imitate the card: not native).
//!   - `Msaa` (more than one sample): Vulkan VUID-vkCmdCopyBufferToImage-dstImage-07973 takes no buffer copy into a multisampled image, so the bytes go
//!     through the `R8_UINT` scratch and the aspect copy of `msaaroute::stencil_route_for` (VK_KHR_maintenance8: the stencil aspect is size-compatible with
//!     `R8_UINT`), by the fused guest-order kernel (`msaamove::msaa_store_stencil_layers`), from the device's bytes in place or from a host staging of the
//!     CPU's. A device without the route is refused `image_msaa_depth_contents_unserved` (`stencil_route_of`'s name).
//!
//! The carry serve of a plane the image DID write (`refill_slots.rs` `serve_newer_slot_stencil`, unit N20-DC2, G487): the same acts, over the route half of the plan
//! (`stencil_route_plan`, no never-written test): the memory is first brought to its newest bytes (the other home and the aspect's own parts written back), then the
//! whole plane is copied in by `serve_stencil_copy` or `serve_stencil_msaa` (both `pub(in images)` for it). Under carry a resolved two-homes plane, and a one-level
//! plane whose HTILE words are not known expanded (the memory's bytes as they are, counted by the caller), have a route too.
//!
//! Cost. A buffer reader: one range lookup in the auxiliary index and, for a stencil range it meets, one row lookup of the owner. The ledger: one more
//! set insert per row (tens of ns) and one more pass at the frame fold. A served read: Plain and Tiled, one detile dispatch or CPU detile and one copy of
//! the plane (about three times its bytes on the device, one time on the CPU route); Msaa, one fused store per layer and sample, one scratch fill and one
//! aspect copy, and for CPU memory one staging copy of the layer; once per buffer write that came after the last copy. A read that passes its check:
//! nothing.

use super::*;

/// How the arena's bytes of a never-held stencil plane reach the image's STENCIL aspect (the module text).
#[derive(Clone, Debug)]
pub(in crate::gpu::native_frame::images) enum StencilServe {
    /// One sample, no HTILE: the detiled bytes by a buffer-to-image copy.
    Plain(NativeLayout),
    /// One sample, HTILE carries the plane and every layer is known expanded: the same copy.
    Tiled(NativeLayout),
    /// More than one sample: the refusal of a device that has no route (`msaaroute::stencil_route_for`), and the plane's multisample layout.
    Msaa(Option<&'static str>, crate::gpu::native_frame::detile::MsaaLayout),
}

/// Unit N20-DC3, fixlist L13c: the draw-per-bit fallback of a multisample stencil plane a device has no copy route for (`msaaroute::stencil_route_for` refused: the device
/// offers neither the depth-to-colour copy nor a storage multisample image). Vulkan has no buffer copy into a multisampled image (VUID-vkCmdCopyBufferToImage-dstImage-07973) and a
/// stencil aspect has no storage use, but a draw writes it: with the stencil test enabled, `compareOp ALWAYS`, `passOp REPLACE`, reference `0xFF` and a `writeMask` of one bit,
/// a draw writes that bit of every covered sample (Vulkan, "Stencil Test": `writeMask` selects the bits `passOp` writes), and the pixel stage discards the samples whose source bit is
/// 0 (the source plane staged as an `R8_UINT` image, read per sample with sample-rate shading). Eight passes cover the eight bits once each, after the aspect is cleared to 0. The
/// pixel stage's bit module and the draw's state belong to lane PS2 (`crates/rdna`, `direct/store`); this file keeps the plan and the call.
pub(in crate::gpu::native_frame::images) const STENCIL_BIT_DRAWS_UNBUILT: &str = "image_msaa_stencil_bit_draws_unbuilt";

/// One pass of the draw-per-bit fallback: the bit of the source the pixel stage keeps, the stencil `writeMask` of the pass and the `reference` it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct StencilBitPass {
    pub bit: u32,
    pub write_mask: u32,
    pub reference: u32,
}

/// The eight passes, lowest bit first. Pure.
pub(in crate::gpu::native_frame::images) fn stencil_bit_passes() -> [StencilBitPass; 8] {
    std::array::from_fn(|i| StencilBitPass { bit: i as u32, write_mask: 1 << i, reference: 0xFF })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The fallback of a multisample stencil plane with no device route: the plane's bytes by eight draws, one for each bit (`stencil_bit_passes`). The hook of the pixel stage's
    /// bit module (lane PS2, not merged into this build): without it the answer is the route's own refusal `no_route`, as before, so nothing changes until it is wired. The call
    /// is made from both serve sites (`serve_never_held_stencil`, `serve_newer_slot_stencil`) with the plane's layout, so the module needs no other change to them.
    pub(in crate::gpu::native_frame::images) fn serve_stencil_bit_draws(&mut self, io: &mut Io<'_>, base: u64, plane_base: u64,
        ms: &crate::gpu::native_frame::detile::MsaaLayout, no_route: &'static str) -> Result<u64, &'static str> {
        let _ = (io, base, plane_base, ms);
        Err(no_route)
    }

    /// Whether the stencil plane of the depth image `e` held at `base` holds nothing the engine wrote and no skipped writer may have changed in the
    /// memory, so the arena's bytes are the plane's contents. See the module text for the per-aspect ledger. Pure; cost: one `stencil_level_mask`
    /// and two range lookups.
    pub(in crate::gpu::native_frame::images) fn stencil_unwritten(&self, base: u64, e: &Entry) -> bool {
        let Some((lo, len)) = e.stencil else { return false };
        let hi = lo.saturating_add(len);
        e.aspect.contains(vk::ImageAspectFlags::STENCIL)
            && e.stencil_fill.is_none()
            && !e.incomplete
            && self.stencil_level_mask(base) == 0
            && !self.contents.ledger.homes.has_skipped_writer(lo, hi)
            && !self.refills.voided.overlaps(lo, hi)
    }

    /// The route and the memory of the stencil plane, when the arena's bytes of it can be given to the image: the plane is unwritten
    /// (`stencil_unwritten`), its layout exists and is the image's (`slice_size` of each layer fills the plane's range), the memory is resident, no
    /// save hole, and no other image holds newer bytes of it (`two_homes`); and the plane's own route applies: Plain, Tiled (every layer known
    /// expanded, one level), or Msaa (the multisample layout). Engine-side and arena facts only (the survey and the act agree). Pure.
    pub(in crate::gpu::native_frame::images) fn stencil_serve_plan(&self, arena: &dyn Arena, base: u64) -> Option<(StencilServe, u64, u64)> {
        let e = self.active.surfaces.get(&base)?;
        if !self.stencil_unwritten(base, e) {
            return None;
        }
        self.stencil_route_plan(arena, base, false)
    }

    /// The route half of [`Self::stencil_serve_plan`], with no test of whether the plane was ever written: how the arena's bytes of the plane at `base` reach the
    /// STENCIL aspect (Plain, Tiled, Msaa), over the plane's layout and memory. The caller has made the arena's bytes the plane's newest (`serve_newer_slot_stencil`
    /// writes the aspect's own parts back first). `carry` (G487, a carry call only): a plane whose other home was written back to the arena for this command
    /// (`carry_home_resolved`) passes the two-homes test, and a one-level plane whose HTILE tile words are not known expanded is Tiled too (the memory's bytes as
    /// they are; the caller counts `CARRY_COMPRESSED_OWED`, the engine decodes no HTILE). Without `carry` the answers are exactly `stencil_serve_plan`'s.
    /// Pure; cost: the plane's checks and three range lookups.
    pub(in crate::gpu::native_frame::images) fn stencil_route_plan(&self, arena: &dyn Arena, base: u64, carry: bool) -> Option<(StencilServe, u64, u64)> {
        let e = self.active.surfaces.get(&base)?;
        let (lo, len) = e.stencil?;
        let plane = e.checked_plane(DsPlane::Stencil, e.image, (0, 1), (0, e.layers)).ok()?;
        let range = GuestRange { base: lo, len };
        let serve = if e.samples > 1 {
            // The plane's multisample layout (one byte an element, its own swizzle mode, one slice a layer) and the fused kernel's words of every layer.
            let ms = plane.msaa_layout().filter(|m| m.frags == e.samples && m.elem_log2 == 0)?;
            if ms.slice_size.checked_mul(u64::from(e.layers)) != Some(len) || (0..e.layers).any(|y| ms.plane_words_all(y, 0, ms.slice_size).is_none()) {
                return None;
            }
            StencilServe::Msaa(msaaroute::stencil_route_for(e, self.transfer_caps()).err(), ms)
        } else {
            let layout = plane.native_layout().ok()?;
            if layout.msaa.is_some() || layout.thick.is_some() || layout.slice_size.checked_mul(u64::from(e.layers)) != Some(len) || layout.mips.len() as u32 != e.levels {
                return None;
            }
            if plane.is_plain() {
                StencilServe::Plain(layout)
            } else if e.levels == 1 && (self.stencil_expanded(base, 0..e.layers) || carry) {
                StencilServe::Tiled(layout)
            } else {
                return None;
            }
        };
        if arena.non_resident(range) || arena.save_hole(range).is_some() || (self.two_homes(arena, base, lo, lo + len) && !(carry && self.carry_home_resolved(base, lo, lo + len))) {
            return None;
        }
        Some((serve, lo, len))
    }

    /// Whether `serve_never_held_stencil` would serve the stencil plane of the depth image at `base` (a texture read refused
    /// `image_plane_buffer_write` is not refused then; a device with no multisample route names its refusal at the act). Pure; the survey asks it.
    pub(in crate::gpu::native_frame::images) fn serves_never_held_stencil(&self, arena: &dyn Arena, base: u64) -> bool {
        self.stencil_serve_plan(arena, base).is_some()
    }

    /// The arena's bytes of the never-held stencil plane of the depth image at `base` are copied into its STENCIL aspect, before the command that
    /// reads the plane. Ok(true): served (the caller checks again). Ok(false): not this case, nothing done. Err: the copy could not be made, by the
    /// refill's own name (`image_gpu_detile_unavailable`, `image_memory_write_not_applied`, `image_msaa_depth_contents_unserved`, a recording failure);
    /// nothing is marked.
    pub(in crate::gpu::native_frame::images) fn serve_never_held_stencil(&mut self, io: &mut Io<'_>, base: u64) -> Result<bool, &'static str> {
        let Some((serve, plane_base, _)) = self.stencil_serve_plan(io.arena, base) else { return Ok(false) };
        // Capture the stamp before reading the source so a concurrent write cannot be mistaken for copied bytes.
        let ownership_stamp = crate::gpu::native_frame::issue::arena::write_stamp();
        let stamp = io.arena.stencil_copy_stamp();
        let bytes = match serve {
            StencilServe::Plain(layout) | StencilServe::Tiled(layout) => self.serve_stencil_copy(io, base, plane_base, &layout)?,
            StencilServe::Msaa(None, ms) => self.serve_stencil_msaa(io, base, plane_base, &ms)?,
            // No device route of the copy: the draw-per-bit fallback (`serve_stencil_bit_draws`; it answers the route's own refusal until the pixel stage's bit module is merged).
            StencilServe::Msaa(Some(why), ms) => self.serve_stencil_bit_draws(io, base, plane_base, &ms, why)?,
        };
        self.note_stencil_copy(base, stamp, ownership_stamp);
        self.refills.refill.stencil.remove(&plane_base);
        self.refills.refill.counts[2] += bytes;
        self.stand.epoch += 1;
        Ok(true)
    }

    /// A validated, recorded copy supplies both the texture's stamp and the layer's buffer ownership.
    pub(in crate::gpu::native_frame::images) fn note_stencil_copy(&mut self, base: u64, stamp: u64, ownership_stamp: u64) {
        let Some(e) = self.active.surfaces.get_mut(&base) else { return };
        e.stencil_served = Some(stamp);
        let layers = e.layers;
        for y in 0..layers {
            self.stencil_mark_equal_at(base, y, true, ownership_stamp);
        }
    }

    /// The Plain and Tiled act: every layer detiled (the device kernel for memory the GPU wrote, the CPU for the rest) and copied into the aspect.
    pub(in crate::gpu::native_frame::images) fn serve_stencil_copy(&mut self, io: &mut Io<'_>, base: u64, plane_base: u64, layout: &NativeLayout) -> Result<u64, &'static str> {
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
                device.push(device_layer(io.arena, plane_base, layout, None, layer)?);
            } else {
                let mut names = BTreeSet::new();
                let done = upload_layers_from(layer, plane_base, layer + 1, layout, None, io.arena, &mut names, &mut staging, &mut cpu_regions);
                if !done.contains(&layer) {
                    // The reasons the bytes could not be read are the holes of this use (as the cell refill names them).
                    for n in names {
                        io.holes.hole(Hole { name: n, addr: plane_base, at: None, area: None, detail: None, span: None });
                    }
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
            }
        }
        self.refill_record(io, base, image, aspect, vk::ImageAspectFlags::STENCIL, super::DepthConv::Exact, device, staging, cpu_regions)
    }

    /// The Msaa act: the layers' guest bytes (the device's in place, or the CPU's staged whole) are the source of the fused store into the `R8_UINT`
    /// scratch and the copy into the stencil aspect (`msaa_store_stencil_layers`). Nothing is recorded before every layer's source is known.
    pub(in crate::gpu::native_frame::images) fn serve_stencil_msaa(&mut self, io: &mut Io<'_>, base: u64, plane_base: u64, ms: &crate::gpu::native_frame::detile::MsaaLayout) -> Result<u64, &'static str> {
        let layers = self.active.surfaces[&base].layers;
        let slice = ms.slice_size;
        enum Source {
            Device(BufRef),
            Host(Vec<u8>),
        }
        let mut sources: Vec<(u32, Source)> = Vec::with_capacity(layers as usize);
        for y in 0..layers {
            let abs = GuestRange { base: plane_base + u64::from(y) * slice, len: slice };
            if io.arena.gpu_written(abs) {
                // The kernel loads dwords: the layer's byte 0 is 4-byte aligned in its buffer, the layer is mapped in one buffer.
                let src = io.arena.locate(abs).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
                if src.offset % 4 != 0 {
                    return Err(name::IMAGE_GPU_WRITTEN_RANGE);
                }
                sources.push((y, Source::Device(src)));
            } else {
                let mut bytes = vec![0u8; slice as usize];
                if let Err(why) = io.arena.read_texture(abs, &mut bytes) {
                    io.holes.hole(Hole { name: why.to_string(), addr: plane_base, at: None, area: None, detail: None, span: None });
                    return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED);
                }
                sources.push((y, Source::Host(bytes)));
            }
        }
        let c = ctx();
        let (mut fills, mut staged) = (Vec::with_capacity(sources.len()), 0u64);
        for (y, source) in &sources {
            match source {
                Source::Device(src) => {
                    io.rec.buffer_use(*src, Use::Read);
                    fills.push(msaaimg::Fill::guest(*y, c.buffer_address(src.buffer).wrapping_add(src.offset), 0, slice));
                }
                Source::Host(bytes) => {
                    let addr = self.msaa_stage(bytes)?;
                    staged += bytes.len() as u64;
                    fills.push(msaaimg::Fill::guest(*y, addr, 0, slice));
                }
            }
        }
        self.msaa_store_stencil_layers(io, base, &fills)?;
        self.refills.refill.counts[1] += u64::from(layers);
        Ok(staged)
    }
}

#[cfg(test)]
mod bit_pass_tests {
    use super::*;

    /// The eight passes name each bit of the byte once, in order, with disjoint one-bit write masks that together are the whole byte and a reference that sets every bit
    /// a pass may write.
    #[test]
    fn the_bit_passes_cover_the_byte_once() {
        let passes = stencil_bit_passes();
        assert_eq!(passes.iter().map(|p| p.bit).collect::<Vec<_>>(), (0..8).collect::<Vec<_>>());
        let mut seen = 0u32;
        for p in passes {
            assert_eq!(p.write_mask.count_ones(), 1);
            assert_eq!(p.write_mask, 1 << p.bit);
            assert_eq!(seen & p.write_mask, 0, "the masks are disjoint");
            seen |= p.write_mask;
            assert_eq!(p.reference & p.write_mask, p.write_mask, "a pass writes its bit set");
        }
        assert_eq!(seen, 0xFF);
        assert_ne!(STENCIL_BIT_DRAWS_UNBUILT, "");
    }
}
