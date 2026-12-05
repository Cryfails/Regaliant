//! The executor's whole-pass operations that touch Vulkan types: the bind's backing claim, the recording command buffer,
//! the SGPR ring's room and the close-time reads of the image cache. Kept out of `open_pass.rs`, whose `OpenPass` holds
//! no Vulkan type (F1). Called by `native_pass::packet::c2w::whole`.
//! native: not yet checked.
use super::super::super::desc::Tsharp;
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

/// The read key of a T# as the image cache resolves it for a sampled read, from this thread's memo or the cache
/// (the lock waited for: a cold close-time read). None: no cached image answers for the T#.
pub(in crate::gpu) fn read_key_of_tsharp(t: &Tsharp) -> Option<ReadKey> {
    let key = match images::key_hit(t, false) {
        Some(k) => k,
        None => images::with(|im| im.resolved_key(t, false)),
    };
    key.as_ref().map(ReadKey::from_image_key)
}

/// `image_hazards` for T# words: the keys of the sampled textures `ts` (the u64 is the T#'s guest address, a label
/// only; a sampled read is never a storage binding) are added to `v` (the attachments' keys on entry, kept), and
/// whether one of `v` may have a fast clear, reload or block copy pending. The checks are `image_hazards`' cache
/// path, under one cache lock; a T# no cached image answers for adds nothing. Close time only (cold).
pub(in crate::gpu) fn image_hazards_keys(ts: &[(Tsharp, u64)], v: &mut Vec<ImageKey>) -> bool {
    use super::super::super::tune;
    images::with(|im| {
        sampled_hazards(ts, v, |t| im.resolved_key(t, false), |_| false)
            || im.clears_pending(v) || im.overwrites_pending(v) || im.block_copies_possible(v) || (tune::depth_views() && im.depth_feed_possible(v))
    })
}

/// The pure part of `image_hazards_keys`: adds the key `resolve` gives each T# to `v`, then asks `pending` about the
/// whole of `v` (attachments first).
pub(in crate::gpu) fn sampled_hazards(ts: &[(Tsharp, u64)], v: &mut Vec<ImageKey>, mut resolve: impl FnMut(&Tsharp) -> Option<ImageKey>, pending: impl FnOnce(&[ImageKey]) -> bool) -> bool {
    for (t, _) in ts {
        if let Some(k) = resolve(t) {
            v.push(k);
        }
    }
    pending(v)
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

    /// The position the executor keeps for a draw it records now: (batch, command-buffer uses). A native suffix is
    /// recorded into the held list and does not step the use count, so its draws are at the position the executor's
    /// own next draw would continue from.
    pub(in crate::gpu) fn pass_draw_end(&self) -> (u64, u64) { (self.batch_count, self.cmd_uses.get()) }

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

#[cfg(test)]
mod tests {
    use super::*;

    fn tsharp(addr: u64) -> Tsharp {
        Tsharp::decode(&[(addr >> 8) as u32, 0, 0, 0, 0, 0, 0, 0])
    }

    fn key(base: u64) -> ImageKey {
        ImageKey { base, format: vk::Format::R8G8B8A8_UNORM, width: 4, height: 4, layers: 1, levels: 1, ty3d: false, cube: false }
    }

    /// (e): the sampled keys are added after the attachments' (kept), a T# no image answers for adds nothing, and the
    /// pending question sees every key: a pending fast clear on a sampled key is a hit.
    #[test]
    fn sampled_keys_follow_the_attachments_and_a_pending_sampled_key_hits() {
        let ts = [(tsharp(0x1000), 0), (tsharp(0x2000), 0), (tsharp(0x3000), 0)];
        let resolve = |t: &Tsharp| (t.base != 0x2000).then(|| key(t.base));
        let mut v = vec![key(0x9000)];
        let seen = std::cell::RefCell::new(Vec::new());
        let hit = sampled_hazards(&ts, &mut v, resolve, |keys| {
            seen.borrow_mut().extend(keys.iter().map(|k| k.base));
            keys.iter().any(|k| k.base == 0x3000)
        });
        assert!(hit);
        assert_eq!(v.iter().map(|k| k.base).collect::<Vec<_>>(), vec![0x9000, 0x1000, 0x3000]);
        assert_eq!(*seen.borrow(), vec![0x9000, 0x1000, 0x3000]);
        // Nothing pending on any of them: no hit.
        let mut v = vec![key(0x9000)];
        assert!(!sampled_hazards(&ts, &mut v, resolve, |_| false));
        // No sampled textures: only the attachments are asked about (the same answer as before).
        let mut v = vec![key(0x9000)];
        assert!(sampled_hazards(&[], &mut v, resolve, |keys| keys.len() == 1));
    }

    #[test]
    fn key_of_inverts_the_read_key() {
        let k = ImageKey { base: 0x40_0000, format: vk::Format::D32_SFLOAT, width: 64, height: 32, layers: 2, levels: 3, ty3d: true, cube: false };
        assert_eq!(key_of(&ReadKey::from_image_key(&k)), k);
    }
}
