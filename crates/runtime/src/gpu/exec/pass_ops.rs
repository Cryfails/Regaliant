//! The executor's whole-pass operations that touch Vulkan types: the bind's backing claim, the recording command buffer,
//! the SGPR ring's room and the close-time reads of the image cache. Kept out of `open_pass.rs`, whose `OpenPass` holds
//! no Vulkan type (F1). Called by `native_pass::packet::c2w::whole`.
//! native: not yet checked.
use super::super::super::images::{self, BackingStamp, ImageKey, ProvenTarget};
use super::super::rres::{BackingHold, PlaceConfig, Refusal as PlaceRefusal};
use super::super::Exec;
use super::{ReadGen, ReadKey};
use ash::vk;

/// A read key as the image cache keys it (the inverse of `ReadKey::from_image_key`).
pub(in crate::gpu) fn key_of(key: &ReadKey) -> ImageKey {
    ImageKey { base: key.base, format: vk::Format::from_raw(key.format), width: key.width, height: key.height,
        layers: key.layers, levels: key.levels, ty3d: key.flags & 1 != 0, cube: key.flags & 2 != 0 }
}

/// The generations a read has now (the witness compare's other side): the lookup generation and the image's write
/// generation, the cache's lock taken without waiting. None: the lock is busy or the image is gone, which a caller
/// treats as a changed read (the pass refuses, strictly).
pub(in crate::gpu) fn read_gen_now(key: &ReadKey) -> Option<ReadGen> {
    let guard = images::IMAGES.try_lock()?;
    let write_gen = guard.as_ref()?.write_gen_of(key_of(key))?;
    Some(ReadGen { lookup_gen: images::LOOKUP_GEN.load(std::sync::atomic::Ordering::Acquire), write_gen })
}

fn place_name(why: PlaceRefusal) -> &'static str {
    match why {
        PlaceRefusal::Batch => "resolver_batch",
        PlaceRefusal::Fe2Off => "resolver_fe2_off",
        PlaceRefusal::Config(_) => "resolver_config",
        PlaceRefusal::Busy(_) => "resolver_busy",
        PlaceRefusal::BufferPlace(_) => "resolver_buffer_place",
        PlaceRefusal::BufferCpw => "resolver_buffer_cpw",
        PlaceRefusal::IndexCpw => "index_cp_write",
        PlaceRefusal::LateRoom => "resolver_late_room",
        PlaceRefusal::MapMoved => "resolver_map_moved",
    }
}

/// The whole-pass close's and bind's access to the executor's own state, for `native_pass::packet::c2w::whole`
/// (its `Backend` impl for `Exec` is a thin wrapper over these).
impl Exec {
    /// The bind's backing claim: the placement walk, the target's stamp, the claim under the commit's guards.
    /// `cas` is the owner's disposition CAS (Ok(None) from the claim is the lost CAS, named by the caller).
    pub(in crate::gpu) fn pass_claim(&mut self, target: &ProvenTarget, cas: impl FnOnce() -> bool) -> Result<Option<BackingHold>, &'static str> {
        let walk = self.begin_place_try(PlaceConfig::read()).map_err(place_name)?;
        let stamp: BackingStamp = images::backing_incarnation(target).map_err(|why| why.name())?;
        self.claim_backing(&walk, &stamp, cas).map_err(|why| why.name())
    }

    /// The recording batch's command buffer, when the executor records.
    pub(in crate::gpu) fn pass_cb(&self) -> Option<vk::CommandBuffer> {
        self.recording.then(|| self.cmd())
    }

    /// The SGPR ring's bytes left in the recording batch (the whole ring when this batch has not used it yet).
    pub(in crate::gpu) fn pass_sgpr_free(&self) -> usize {
        use super::super::super::native_pass::direct::ring::RING_BYTES;
        let Some(slot) = self.slots.get(self.cur) else { return 0 };
        match self.c2w_sgpr.borrow().get(&slot.cpool) {
            Some(ring) if ring.batch == self.batch_count => RING_BYTES.saturating_sub(ring.used),
            _ => RING_BYTES,
        }
    }

    /// The batch recording now.
    pub(in crate::gpu) fn pass_batch(&self) -> u64 { self.batch_count }

    /// Core2, a held stretch or a past run records the executor's work: not the CP's own recording.
    pub(in crate::gpu) fn pass_private(&self) -> bool { self.rec2 || self.held || self.past }

    /// The old core's open rendering ends before the suffix's leading barrier (`end_rendering_before_barrier`).
    pub(in crate::gpu) fn pass_leading_end(&mut self) { self.end_rendering_before_barrier(); }

    /// After a published pass: the C3 graphics state is invalidated and no rendering is open, so the old core's
    /// next draw binds as after a barrier.
    pub(in crate::gpu) fn pass_after_publish(&mut self) {
        self.invalidate_c3_graphics();
        self.rendering = None;
    }
}
