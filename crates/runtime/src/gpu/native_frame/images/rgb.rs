//! Full-extent RGB without alpha. Only an actual completed raster store
//! and an unchanged sampled view can spend this proof. The ordinary cover
//! stays empty and the guest byte range has an explicitly unknown home.
use super::*;

fn rgb_components(mask: u8, swizzle: [i32; 4]) -> bool {
    use vk::ComponentSwizzle as C;
    mask != 0 && mask < 15 && swizzle.iter().enumerate().all(|(i, &component)| {
        if mask & (1 << i) == 0 { return true; }
        match C::from_raw(component) {
            C::IDENTITY => i < 3,
            C::R | C::G | C::B => true,
            // No implicit, constant or preserved alpha evidence.
            _ => false,
        }
    })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    fn rgb_view(&self, s: &Surface, purpose: Purpose) -> Option<(&Entry, &ViewKey)> {
        let base = s.base;
        let e = self.active.surfaces.get(&base)?;
        if self.canon(base) != base || self.stand.on || e.made != Made::Color
            || e.image != s.image || s.image == vk::Image::null() || s.view == vk::ImageView::null()
            || e.format != vk::Format::R16G16B16A16_SFLOAT || e.format != s.format
            || e.aspect != vk::ImageAspectFlags::COLOR || s.aspect != e.aspect || s.image_aspect != e.aspect
            || (e.width, e.height, 1) != (s.extent.width, s.extent.height, s.extent.depth)
            || e.width == 0 || e.height == 0 || e.volume || (e.samples, e.levels, e.layers) != (1, 1, 1)
            || e.sparse.is_some() || e.dense.is_some() || !e.device_value.is_empty()
            || e.incomplete || e.stale || e.compressed() || !e.deferred.is_empty()
            || !e.created_holes || e.layout.is_err() || e.range?.0 != base || e.cell_span(0, 0).is_none()
            || e.replay_map_order_unproven() || self.refill_view_owed(base, (0, 0), (0, 1))
        {
            return None;
        }
        let (key, _) = e.views.iter().find(|(_, view)| **view == s.view)?;
        (key.purpose == purpose && key.format == e.format.as_raw() && key.aspect == e.aspect.as_raw()
            && key.ty == vk::ImageViewType::TYPE_2D.as_raw() && key.levels == (0, 1)
            && key.layers == (0, 1) && key.slices == (0, 0) && key.min_lod == 0).then_some((e, key))
    }

    pub(super) fn rgb_start(&self, surface: &Surface) -> bool {
        let Some((e, view)) = self.rgb_view(surface, Purpose::Color) else { return false };
        let cell = (surface.base, 0, 0);
        let ledger = &self.contents.ledger;
        let Some((a, b)) = e.cell_span(0, 0) else { return false };
        if a >= b || ledger.homes.has_skipped_writer(a, b)
            || view.comps != [0; 4] || e.saved_gpu || e.native_made || e.prior_shape_wrote
            || ledger.recorded.contains(&cell) || ledger.refused.contains(&cell)
            || ledger.dropped.contains(&cell) || ledger.cover.contains_key(&cell)
            || ledger.last_color_store(cell).is_some() || ledger.latest.contains_key(&surface.base)
        {
            return false;
        }
        // A fresh uncompressed color image can inherit a start hole from
        // old depth metadata in its backing span. The full RGB overwrite
        // needs none of those starting bytes. Refill and producer debts
        // still require the ordinary attachment path.
        let holes = attachment::holes_at(self, surface, 0, (0, 1), (0, 0, e.width, e.height));
        !holes.is_empty() && holes.iter().all(|h| matches!(h.name.as_str(),
            hole::IMAGE_CONTENTS_UNPROVEN | hole::READ_BEFORE_WRITE | name::TARGET_HTILE))
    }

    pub(super) fn rgb_sample(&self, surface: &Surface, uses: ImageUses) -> bool {
        if !uses.sample || uses.sample_mask == 0 || uses.sample_mask >= 15
            || uses.gather || uses.fetch || uses.store || uses.other || uses.compared
            || uses.prt_tfe || uses.array_form || uses.forms != envelope::F_SAMPLE_LZ
        {
            return false;
        }
        let cell = (surface.base, 0, 0);
        let ledger = &self.contents.ledger;
        let Some(ColorStore::Raster { end, .. }) = ledger.last_color_store(cell) else { return false };
        if end.rgb_image != Some(surface.image) || !end.finished() || !ledger.recorded.contains(&cell)
            || ledger.refused.contains(&cell) || ledger.cover.contains_key(&cell)
        {
            return false;
        }
        let Some((e, view)) = self.rgb_view(surface, Purpose::Sampled) else { return false };
        let Some((a, b)) = e.cell_span(0, 0) else { return false };
        rgb_components(uses.sample_mask, view.comps)
            && ledger.latest.get(&surface.base).is_some_and(|&stamp| ledger.homes.holds_rgb_marker(a, b, stamp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use crate::gpu::native_frame::draw::color_pass::{End, Read};
    use std::mem::ManuallyDrop;

    fn fixture() -> (ManuallyDrop<NativeImages>, Read, Surface, ImageUses) {
        fixture_with_pending(hole::READ_BEFORE_WRITE)
    }

    fn fixture_with_pending(pending: &str) -> (ManuallyDrop<NativeImages>, Read, Surface, ImageUses) {
        let base = 0x1000_0000;
        let layout = NativeLayout::new_evidence(&SurfaceDesc {
            sw_mode: 27, format: 71, width: 512, height: 512, levels: 1, slices: 1, linear_pitch: None,
        }, crate::gpu::native_frame::detile::GAME_PIPES).unwrap();
        let mut images = ManuallyDrop::new(NativeImages::new());
        let mut e = alias::tests::entry(base, layout, 1, 1, Made::Color);
        e.created_holes = true;
        e.pending.push(pending.into());
        e.format = vk::Format::R16G16B16A16_SFLOAT;
        e.image = vk::Image::from_raw(101);
        let target = Surface { base, image: e.image, view: vk::ImageView::from_raw(102), format: e.format,
            extent: vk::Extent3D { width: 512, height: 512, depth: 1 }, aspect: e.aspect, image_aspect: e.aspect };
        let sample = Surface { view: vk::ImageView::from_raw(103), ..target };
        let key = ViewKey { ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), aspect: e.aspect.as_raw(),
            comps: [0; 4], levels: (0, 1), layers: (0, 1), min_lod: 0, slices: (0, 0), purpose: Purpose::Color };
        e.views.insert(key, target.view);
        e.views.insert(ViewKey { purpose: Purpose::Sampled, ..key }, sample.view);
        e.last = Some(target);
        images.surf_insert(base, e);
        let uses = ImageUses { sample: true, sample_mask: 7, forms: envelope::F_SAMPLE_LZ, ..ImageUses::default() };
        (images, Read { surface: target, level: 0, layers: (0, 1), samples: 1 }, sample, uses)
    }

    fn release(mut images: ManuallyDrop<NativeImages>) {
        images.active.surfaces.clear();
        drop(ManuallyDrop::into_inner(images));
    }

    fn store(images: &mut NativeImages, target: Read) -> Arc<End> {
        let at = At { queue: 3, submit: 5, packet: 0, seq: 7 };
        let mut pass = End::new(at, 19);
        pass.rgb_image = Some(target.surface.image);
        let end = Arc::new(pass);
        assert!(images.fresh_rgb_target(&target.surface));
        images.record_color_stores(&[Some(target)], &end, at);
        end
    }

    #[test]
    fn colorload_first_overwrite_requires_the_same_view_command_and_finished_pass() {
        let at = At { queue: 3, submit: 5, packet: 0, seq: 7 };
        let area = (0, 0, 512, 512);
        for mode in ["whole", "later", "different_view", "no_proof", "refill"] {
            let (mut images, target, sample, _) = fixture();
            let mut pass = End::new(at, 19);
            if mode != "no_proof" {
                pass.opening_area = area;
                let surface = if mode == "different_view" { sample } else { target.surface };
                pass.opening_reads.push(Read { surface, ..target });
            }
            let end = Arc::new(pass);
            let writer = if mode == "later" { At { seq: 8, ..at } } else { at };
            if mode == "refill" {
                images.refill_mark(GuestRange { base: target.surface.base, len: 1 });
            }
            images.record_color_stores(&[Some(target)], &end, writer);
            assert!(!images.color_load_holes(&target.surface, (0, 1), area).is_empty());
            end.finish();
            assert_eq!(images.color_load_holes(&target.surface, (0, 1), area).is_empty(), mode == "whole", "{mode}");
            assert_eq!(images.unproven_contents(sample.base, 0, 0, (0, 1)).is_none(), mode == "whole", "{mode}");
            release(images);
        }
    }

    #[test]
    fn colorload_two_finished_opening_rectangles_union_without_filling_the_gap() {
        let (mut images, target, sample, _) = fixture();
        let at = At { queue: 3, submit: 5, packet: 0, seq: 7 };
        let area = (0, 0, 512, 512);
        let left = (0, 0, 256, 512);
        let right = (256, 0, 512, 512);
        let record = |images: &mut NativeImages, at, rect| {
            let mut pass = End::new(at, 19);
            pass.opening_area = rect;
            pass.opening_reads.push(target);
            let end = Arc::new(pass);
            images.record_color_stores(&[Some(target)], &end, at);
            end
        };
        let first = record(&mut images, at, left);
        assert!(!images.color_load_holes(&target.surface, (0, 1), left).is_empty());
        first.finish();
        assert!(images.color_load_holes(&target.surface, (0, 1), left).is_empty());
        assert!(!images.color_load_holes(&target.surface, (0, 1), right).is_empty());
        assert!(images.unproven_contents(sample.base, 0, 0, (0, 1)).is_some());

        let second = record(&mut images, At { seq: 8, ..at }, right);
        assert!(!images.color_load_holes(&target.surface, (0, 1), area).is_empty());
        second.finish();
        assert!(images.color_load_holes(&target.surface, (0, 1), area).is_empty());
        assert!(images.unproven_contents(sample.base, 0, 0, (0, 1)).is_none());

        images.refuse_color_area(target.surface.base, 0, (0, 1), right);
        assert!(images.color_load_holes(&target.surface, (0, 1), left).is_empty());
        assert!(!images.color_load_holes(&target.surface, (0, 1), right).is_empty());
        release(images);
    }

    #[test]
    fn rgb_only_completed_store_is_sampled_never_whole_or_alpha() {
        check_rgb_only_completed_store(hole::READ_BEFORE_WRITE);
    }

    #[test]
    fn rgb_htile_only_completed_store_is_sampled_never_whole_or_alpha() {
        check_rgb_only_completed_store(name::TARGET_HTILE);
    }

    fn check_rgb_only_completed_store(pending: &str) {
        let (mut images, target, s, uses) = fixture_with_pending(pending);
        assert!(images.color_load_holes(&target.surface, (0, 1), (0, 0, 512, 512))
            .iter().any(|h| h.name == pending));
        assert!(!images.sampled_rgb_current(&s, uses));
        let pass = store(&mut images, target);
        assert!(!images.sampled_rgb_current(&s, uses));
        pass.finish();
        assert!(images.sampled_rgb_current(&s, uses));
        assert!(!images.fresh_rgb_target(&target.surface));
        for mask in [0, 8, 15] {
            assert!(!images.sampled_rgb_current(&s, ImageUses { sample_mask: mask, ..uses }));
        }
        assert!(!images.sampled_rgb_current(&s, ImageUses { store: true, ..uses }));
        assert!(!images.sampled_rgb_current(&s, ImageUses { gather: true, ..uses }));
        assert!(!images.sampled_rgb_current(&target.surface, uses));
        assert!(!images.sampled_rgb_current(&Surface { image: vk::Image::from_raw(222), ..s }, uses));
        assert!(images.unproven_contents(s.base, 0, 0, (0, 1)).is_some());
        assert!(images.display_source(s.base).is_err());
        assert!(!images.color_load_holes(&target.surface, (0, 1), (0, 0, 1, 1)).is_empty());
        let (a, b) = images.active.surfaces[&s.base].cell_span(0, 0).unwrap();
        assert_eq!(images.contents.ledger.homes.unknown_over(a, b), Some(hole::IMAGE_CONTENTS_UNPROVEN));
        images.homes_memory_written(GuestRange { base: a + 5, len: 1 });
        assert!(!images.sampled_rgb_current(&s, uses));
        release(images);
    }

    #[test]
    fn rgb_htile_start_still_requires_a_fresh_uncompressed_target_without_debt() {
        let (mut images, target, s, _) = fixture_with_pending(name::TARGET_HTILE);
        assert!(images.fresh_rgb_target(&target.surface));
        assert!(!images.fresh_rgb_target(&s));

        let e = images.active.surfaces.get_mut(&s.base).unwrap();
        e.metadata = true;
        assert!(!images.fresh_rgb_target(&target.surface));
        let e = images.active.surfaces.get_mut(&s.base).unwrap();
        e.metadata = false;
        e.dcc = true;
        assert!(!images.fresh_rgb_target(&target.surface));
        let e = images.active.surfaces.get_mut(&s.base).unwrap();
        e.dcc = false;
        e.pending.push(name::TARGET_DCC.into());
        assert!(!images.fresh_rgb_target(&target.surface));
        let e = images.active.surfaces.get_mut(&s.base).unwrap();
        e.pending.pop();
        let (a, b) = e.cell_span(0, 0).unwrap();

        images.refill_mark(GuestRange { base: a, len: 1 });
        assert!(images.refill_view_owed(s.base, (0, 0), (0, 1)));
        assert!(!images.fresh_rgb_target(&target.surface));
        images.refill_cleared(s.base, 0, 0, (0, 1));
        assert!(images.fresh_rgb_target(&target.surface));

        images.contents.ledger.homes.put(a, b, ledger::Home::Unknown(hole::READ_BEFORE_WRITE), 1);
        assert!(!images.fresh_rgb_target(&target.surface));
        images.contents.ledger.initialize_cell((s.base, 0, 0));
        assert!(images.color_load_holes(&target.surface, (0, 1), (0, 0, 512, 512)).is_empty());
        assert!(!images.fresh_rgb_target(&target.surface));
        release(images);
    }

    #[test]
    fn rgb_full_load_wins_and_alias_or_remap_kills_channel_proof() {
        let (mut images, target, s, _) = fixture();
        images.contents.ledger.initialize_cell((s.base, 0, 0));
        assert!(!images.fresh_rgb_target(&target.surface));
        assert!(images.color_load_holes(&target.surface, (0, 1), (0, 0, 512, 512)).is_empty());
        release(images);
        let (mut images, target, s, uses) = fixture();
        store(&mut images, target).finish();
        assert!(images.sampled_rgb_current(&s, uses));
        images.contents.ledger.unprove_cell(&(s.base, 0, 0));
        assert!(!images.sampled_rgb_current(&s, uses));
        release(images);
    }

    #[test]
    fn rgb_view_uses_resolved_components_for_each_requested_lane() {
        use vk::ComponentSwizzle as C;
        let map = [C::G.as_raw(), C::A.as_raw(), C::B.as_raw(), C::R.as_raw()];
        assert!(!rgb_components(7, map));
        assert!(rgb_components(5, map));
        assert!(rgb_components(8, map));
        assert!(!rgb_components(8, [0; 4]));
        assert!(!rgb_components(1, [C::ONE.as_raw(); 4]));
    }
}
