//! A Dref descriptor names the color encoding of its depth aspect. When an
//! alternate color view is active, look up the same format we would allocate.
//! Never create another copy over a shadowed or refused depth incarnation.
use super::*;
use crate::gpu::native_frame::resource as history;

pub(in crate::gpu::native_frame) struct ParkedDepthComparison {
    base: u64,
    previous: vk::Image,
    ask: AskedShape,
    image: vk::Image,
    source: Surface,
    key: ViewKey,
    extent: vk::Extent3D,
    pub sources: Vec<history::ImageSource>,
    pub access: history::Access,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn verify_parked_view(
        versions: &dyn history::ResourceHistory,
        image: history::ImageId,
        surface: Surface,
        layout: &history::ImageLayout,
        runs: &[history::Backing],
        metadata: Option<&dyn history::ContentState>,
        access: history::Access,
        carry: bool,
    ) -> Result<history::ViewDecision, &'static str> {
        use history::{Blocker, Content, Evidence, Region, Resource, checked_end};
        let end = checked_end(layout.plane)?;
        // A compressed native image can be retained. Metadata with an external
        // producer must be revalidated as a separate resource before restoring.
        if layout.layers == 0 || layout.layout.mips.is_empty()
            || layout.stride == 0 || surface.aspect != layout.aspect || surface.base != layout.plane.base
            || layout.stride.checked_mul(u64::from(layout.layers)) != Some(layout.plane.len)
            || layout.layout.mips.iter().all(|mip| mip.offset != 0)
        {
            return Err(name::SURFACE_ALIAS);
        }
        for &bytes in layout.metadata.iter() {
            metadata.ok_or("resource_view_metadata_unproven")?.metadata(bytes, access)?;
        }
        let mut clips = Vec::new();
        for layer in 0..layout.layers {
            let layer_base = layout.plane.base + layout.stride * u64::from(layer);
            for (index, mip) in layout.layout.mips.iter().enumerate() {
                let next = layout.layout.mips.iter().map(|m| m.offset)
                    .filter(|&offset| offset > mip.offset).min().unwrap_or(layout.stride);
                if next > layout.stride || next <= mip.offset || layer_base + next > end {
                    return Err(name::SURFACE_ALIAS);
                }
                let level = u32::try_from(index).map_err(|_| name::SURFACE_ALIAS)?;
                let span = Span { base: surface.base, lo: level, hi: level, first: layer, count: 1 };
                let resource = Resource::Image { id: image, surface, span };
                let bytes = GuestRange { base: layer_base + mip.offset, len: next - mip.offset };
                let cell = Region { resource, bytes, rect: None, z: None, samples: None };
                clips.clear();
                versions.inspect(cell, runs, access, &mut |clip, evidence| {
                    let held = match evidence {
                        Evidence::Version(held) => held,
                        Evidence::Missing(why) => return Err(why),
                        Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(*why),
                        Evidence::Blocked(Blocker::Possible(_)) => return Err("unrun_writer_read"),
                    };
                    let Resource::Image { id, span: actual, surface: bound } = held.region.resource else {
                        return Err(name::SURFACE_ALIAS);
                    };
                    if id != image || bound.image != surface.image || bound.aspect != surface.aspect
                        || actual.lo != level || actual.hi != level || layer < actual.first
                        || actual.first.checked_add(actual.count).is_none_or(|end| layer >= end)
                        || clip.resource != resource || clip.rect.is_some() || clip.z.is_some() || clip.samples.is_some()
                    {
                        return Err(name::SURFACE_ALIAS);
                    }
                    match held.content {
                        Content::Pending { .. } => return Err("resource_view_pending"),
                        Content::Unknown(why) => return Err(why),
                        _ => {}
                    }
                    let mut resident = runs.iter().filter_map(|run| run.clip(clip.bytes).ok());
                    let current = resident.next().ok_or("resource_missing_backing")?;
                    let others: Vec<history::Backing> = resident.collect();
                    if !others.is_empty() && !carry {
                        return Err(name::IMAGE_TWO_HOMES);
                    }
                    // Unit N2c, G487 carry: more than one retained run holds the clip's bytes; the version is checked against each of them.
                    for other in others {
                        versions.revalidate(held.id, clip, other, access)?;
                    }
                    versions.revalidate(held.id, clip, current, access)?;
                    clips.push(clip.bytes);
                    Ok(())
                })?;
                clips.sort_unstable_by_key(|clip| clip.base);
                let mut cursor = bytes.base;
                for &clip in &clips {
                    if clip.base != cursor {
                        return Err(name::SURFACE_ALIAS);
                    }
                    cursor = checked_end(clip)?;
                }
                if cursor != checked_end(bytes)? {
                    return Err(name::SURFACE_ALIAS);
                }
            }
        }
        Ok(history::ViewDecision::Restore(image))
    }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Validate the exact incarnation and subresources named by the prepared
    /// comparison. History supplies the current partition even for a parked
    /// Vulkan object. The caller must pin the proofs and arrange queue order
    /// before binding; this check never changes ownership or restores texels.
    pub(in crate::gpu::native_frame) fn plan_parked_depth_compare(
        versions: &dyn history::ResourceHistory,
        depth: &dyn history::DepthImport,
        image: history::ImageId,
        surface: Surface,
        view: Span,
        runs: &[history::Backing],
        metadata: Option<&dyn history::ContentState>,
        access: history::Access,
    ) -> Result<history::ViewDecision, &'static str> {
        Self::plan_parked_depth_compare_in(versions, depth, image, surface, view, runs, metadata, access, false)
    }

    /// [`Self::plan_parked_depth_compare`] with the carry rule (unit N2c): `carry` (live G487 carry) checks the version against every retained run that
    /// holds a clip instead of refusing a clip two runs hold `image_two_homes`.
    pub(in crate::gpu::native_frame) fn plan_parked_depth_compare_in(
        versions: &dyn history::ResourceHistory,
        depth: &dyn history::DepthImport,
        image: history::ImageId,
        surface: Surface,
        view: Span,
        runs: &[history::Backing],
        metadata: Option<&dyn history::ContentState>,
        access: history::Access,
        carry: bool,
    ) -> Result<history::ViewDecision, &'static str> {
        Self::check_parked_depth_compare(versions, Some(depth), image, surface, view, runs, &[], metadata, access, carry, &mut |_, _| Ok(()))
    }

    fn check_parked_depth_compare(
        versions: &dyn history::ResourceHistory,
        depth: Option<&dyn history::DepthImport>,
        image: history::ImageId, surface: Surface, view: Span, runs: &[history::Backing], device: &[GuestRange],
        metadata: Option<&dyn history::ContentState>, access: history::Access, carry: bool,
        accept: &mut dyn FnMut(history::Region, &history::ResourceVersion) -> Result<(), &'static str>,
    ) -> Result<history::ViewDecision, &'static str> {
        use history::{Blocker, CellPart, ClearValue, Content, DepthRoute, Evidence, Region, Resource, split_by_device};
        use history::DepthImport as _;
        let layout = versions.layout(image, vk::ImageAspectFlags::DEPTH)?;
        Self::check_resource_layout(layout)?;
        let last_layer = view.first.checked_add(view.count).ok_or(name::SURFACE_ALIAS)?;
        if view.base != surface.base || surface.base != layout.plane.base
            || surface.format != layout.format || surface.aspect != layout.aspect
            || surface.aspect != vk::ImageAspectFlags::DEPTH || !surface.image_aspect.contains(surface.aspect)
            || surface.image == vk::Image::null() || surface.view == vk::ImageView::null()
            || view.lo > view.hi || view.hi as usize >= layout.layout.mips.len()
            || view.count == 0 || last_layer > layout.layers
            || !matches!(access, history::Access::Gpu { usage: Use::Read, .. })
        {
            return Err(name::SURFACE_ALIAS);
        }
        for &bytes in layout.metadata.iter() {
            metadata.ok_or("resource_view_metadata_unproven")?.metadata(bytes, access)?;
        }
        for level in view.lo..=view.hi {
            for layer in view.first..last_layer {
                let span = Span { lo: level, hi: level, first: layer, count: 1, ..view };
                let bytes = Self::resource_cell_bytes(layout, level, layer)?;
                let resource = Resource::Image { id: image, surface, span };
                let cell = Region { resource, bytes, rect: None, z: None, samples: None };
                let mut end = bytes.base;
                let mut pieces = Vec::new();
                // The bytes of a block of a sparse image no memory is bound to are the device's value: no version, no import; the part counts
                // as covered. Every other part is checked against the history, as before.
                for piece in split_by_device(bytes, device)? {
                    let part = match piece {
                        CellPart::Device(range) => {
                            pieces.push(range);
                            continue;
                        }
                        CellPart::Bound(range) => range,
                    };
                    versions.inspect(Region { bytes: part, ..cell }, runs, access, &mut |clip, evidence| {
                        let source = match evidence {
                            Evidence::Version(source) => source,
                            Evidence::Missing(why) => return Err(why),
                            Evidence::Blocked(Blocker::Skipped { why, .. }) => return Err(*why),
                            Evidence::Blocked(Blocker::Possible(store)) => return Err(store.why),
                        };
                        let Resource::Image { id, surface: bound, span: actual } = source.region.resource else {
                            return Err(name::SURFACE_ALIAS);
                        };
                        if id != image || bound.image != surface.image || bound.base != view.base
                            || bound.aspect != surface.aspect || bound.format != surface.format
                            || actual.lo != level || actual.hi != level || layer < actual.first
                            || actual.first.checked_add(actual.count).is_none_or(|end| layer >= end)
                            || clip.resource != resource || clip.rect.is_some() || clip.z.is_some() || clip.samples.is_some()
                        {
                            return Err(name::SURFACE_ALIAS);
                        }
                        match source.content {
                            Content::Native | Content::Clear(ClearValue::Depth(_)) => (),
                            Content::Unknown(why) => return Err(why),
                            Content::Pending { .. } => return Err("resource_view_pending"),
                            _ => return Err(name::TARGET_DEPTH_STORAGE_CHANGED),
                        }
                        let mut covering = runs.iter().filter_map(|run| run.clip(clip.bytes).ok());
                        let current = covering.next().ok_or("resource_missing_backing")?;
                        let others: Vec<history::Backing> = covering.collect();
                        if !others.is_empty() && !carry {
                            return Err(name::IMAGE_TWO_HOMES);
                        }
                        let original_view = Region { resource: Resource::Image { id, surface: bound, span }, ..clip };
                        // Unit N2c, G487 carry: more than one retained run holds the clip's bytes; the version is checked against each of them.
                        for other in others {
                            versions.revalidate(source.id, original_view, other, access)?;
                        }
                        let proof = versions.revalidate(source.id, original_view, current, access)?;
                        // The producer can cover more than this request. Give F
                        // exactly the clip A revalidated, in the source view's coordinates.
                        let clipped;
                        let source = if original_view == proof.region && current == proof.backing {
                            proof
                        } else {
                            clipped = history::ResourceVersion { region: original_view, backing: current, ..proof.clone() };
                            &clipped
                        };
                        let native = depth_layout::NativeDepthImport {
                            history: versions, backing: current, unrestricted_depth: false, graphics: false,
                            offer: plane_msaa::PlaneMsaaOffer::NONE,
                        };
                        let route = match depth {
                            Some(depth) => depth.import(source, layout, clip, access)?,
                            None => native.import(source, layout, original_view, access)?,
                        };
                        if route != DepthRoute::Sample {
                            return Err(name::TARGET_DEPTH_STORAGE_CHANGED);
                        }
                        pieces.push(clip.bytes);
                        accept(original_view, source)?;
                        Ok(())
                    })?;
                }
                pieces.sort_unstable_by_key(|piece| piece.base);
                for piece in pieces {
                    if piece.base != end { return Err(hole::READ_BEFORE_WRITE); }
                    end = history::checked_end(piece)?;
                }
                if end != history::checked_end(bytes)? {
                    return Err(hole::READ_BEFORE_WRITE);
                }
            }
        }
        Ok(history::ViewDecision::Restore(image))
    }

    /// Try the retained native view before a comparison enters the generic
    /// texture refill/reshape path. `access` is the real consuming operation.
    /// The caller may retry after arranging a pending queue dependency.
    pub(in crate::gpu::native_frame) fn stage_parked_depth_comparison(
        &mut self, io: &mut Io<'_>, s: &TextureSpec, uses: ImageUses,
        access: history::Access, metadata: Option<&dyn history::ContentState>,
    ) -> Result<Option<ParkedDepthComparison>, &'static str> {
        use history::{Access, Region, Resource};
        let Some(format) = Self::texture_compare_candidate(s, false, uses) else { return Ok(None) };
        let base = s.t.base;
        let family = Family { format, ..family_of_spec(s) };
        let Some(parked) = self.contents.parked.get(&base) else { return Ok(None) };
        let mut matches = parked.iter().filter(|p| family_of(&p.e) == family);
        let Some(p) = matches.next() else { return Ok(None) };
        let Some(active) = self.active.surfaces.get(&base) else { return Ok(None) };
        if family_of(active) == family || active.aspect != vk::ImageAspectFlags::COLOR { return Ok(None); }
        if p.shadowed || matches.next().is_some()
            || p.e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
            || active.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
            || (matches!(s.dim, Dim::Cube | Dim::CubeArray) && (p.e.made != Made::Depth || !p.e.cube_ok))
        {
            return Err(name::SURFACE_ALIAS);
        }
        let previous = active.image;
        let Access::Gpu { usage: Use::Read, .. } = access else { return Err(name::SURFACE_ALIAS) };
        p.e.check_texture_plane(DsPlane::Depth, s, false)?;
        // A sparse parked image: the bytes of its blocks no memory is bound to are the device's value. A sparse image the record shows fully
        // bound, or whose record refuses, keeps the refusal it always had (no value is newly refused).
        let device = if p.e.sparse.is_some() {
            match self.sparse_entry_reach_now(&p.e, vk::ImageAspectFlags::DEPTH)? {
                crate::gpu::native_frame::images::ledger::alias::SparseReach::Device(ranges) => ranges,
                _ => return Err(name::SURFACE_ALIAS),
            }
        } else {
            Vec::new()
        };
        let image = p.e.image;
        let level_end = s.base_level.checked_add(s.view_levels).filter(|&end| end > s.base_level).ok_or(name::SURFACE_ALIAS)?;
        let span = Span { base, lo: s.base_level, hi: level_end - 1, first: s.base_layer, count: s.view_layers };
        let (plane_base, len) = p.e.range.ok_or(name::SURFACE_ALIAS)?;
        // Resolve backing as a guest range. The regular active-image lookup
        // rejects a parked handle, which is checked by identity below instead.
        let mut backing = Vec::new();
        for part in history::split_by_device(GuestRange { base: plane_base, len }, &device)? {
            // The guest holds no memory under a non-resident block: only the bound bytes have a run.
            if let history::CellPart::Bound(bytes) = part {
                backing.extend(self.resource_backing(io.arena, Region {
                    resource: Resource::Host, bytes, rect: None, z: None, samples: None,
                })?);
            }
        }
        let mut retained = None;
        for &run in &backing {
            self.contents.ledger.history.visit_backed(run, &mut |version| {
                if let Resource::Image { id, surface, .. } = version.region.resource
                    && surface.image == image && surface.aspect == vk::ImageAspectFlags::DEPTH
                {
                    retained = Some((id, surface));
                }
                Ok(())
            })?;
            if retained.is_some() { break; }
        }
        let (id, source) = retained.ok_or(hole::READ_BEFORE_WRITE)?;
        self.refresh_parked_depth_sources(id, source, span, &backing)?;
        Self::check_parked_depth_compare(self.image_content_history(), None, id, source, span, &backing, &device, metadata, access, self.carrying(),
            &mut |_, _| Ok(()))?;
        let layout = self.image_content_history().layout(id, source.aspect)?;
        let mut sources = Vec::new();
        for level in span.lo..=span.hi {
            for layer in span.first..span.first.checked_add(span.count).ok_or(name::SURFACE_ALIAS)? {
                let cell = crate::gpu::native_frame::ranges::image_cell(id, layout, source, level, layer)?;
                sources.extend(self.retained_image_sources(io.arena, cell, access, None)?);
            }
        }
        if !self.depth_compare_format(format) { return Err(name::TARGET_DEPTH_STORAGE_CHANGED); }
        let min_lod = view_min_lod(&s.t, s.view_levels, false, crate::gpu::vk::image_view_min_lod(), uses)?;
        let ask = AskedShape { family, stencil: false, plane_of_held: false, write: false };
        let ty = match s.dim {
            Dim::D2 => vk::ImageViewType::TYPE_2D,
            Dim::Cube | Dim::CubeArray => vk::ImageViewType::CUBE_ARRAY,
            _ => vk::ImageViewType::TYPE_2D_ARRAY,
        };
        let key = ViewKey {
            ty: ty.as_raw(), format: format.as_raw(), aspect: vk::ImageAspectFlags::DEPTH.as_raw(),
            comps: [s.swizzle.r.as_raw(), s.swizzle.g.as_raw(), s.swizzle.b.as_raw(), s.swizzle.a.as_raw()],
            levels: (span.lo, s.view_levels), layers: (span.first, span.count), min_lod,
            slices: (0, 0), purpose: Purpose::Sampled,
        };
        let extent = vk::Extent3D { width: (s.t.width >> span.lo).max(1), height: (s.t.height >> span.lo).max(1), depth: 1 };
        Ok(Some(ParkedDepthComparison { base, previous, ask, image, source, key, extent, sources, access }))
    }

    pub(in crate::gpu::native_frame) fn restore_parked_depth_comparison(
        &mut self, request: ParkedDepthComparison,
    ) -> Result<Surface, &'static str> {
        if self.active.surfaces.get(&request.base).is_none_or(|entry| entry.image != request.previous) {
            return Err("resource_version_changed");
        }
        self.retain_image_sources(&request.sources, request.access)?;
        self.restore_proven_depth_shape(request.base, request.ask, request.image)?;
        let view = self.view(request.base, request.key)?;
        let target = self.register_bound_surface(Surface { view, extent: request.extent, ..request.source })?;
        self.stamp_use(request.base);
        Ok(target)
    }

    pub(in crate::gpu::native_frame::images) fn parked_compare_family(
        &self,
        s: &TextureSpec,
        twin: Option<vk::Format>,
    ) -> Result<Family, &'static str> {
        let color = family_of_spec(s);
        let Some(format) = twin else { return Ok(color) };
        let base = s.t.base;
        let Some(parked) = self.contents.parked.get(&base) else {
            return Ok(color);
        };
        let Some(active) = self.active.surfaces.get(&base) else {
            return Ok(color);
        };
        if active.aspect != vk::ImageAspectFlags::COLOR || family_of(active) == color {
            return Ok(color);
        }
        let depth = Family { format, ..color };
        let mut candidates = parked.iter().filter(|p| family_of(&p.e) == depth);
        let Some(p) = candidates.next() else {
            return Ok(color);
        };
        // Reshape itself rejects a held writer or a shadowed match. Do not
        // change the lookup to a different format to get around that refusal.
        if p.shadowed || self.wrote(base, active) {
            return Ok(depth);
        }
        if candidates.next().is_some()
            || parked.iter().any(|other| family_of(&other.e) == color)
            || active.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
            || any_layer(&self.contents.ledger.refused, base)
            || any_layer(&self.contents.ledger.recorded, base)
        {
            return Err(name::SURFACE_ALIAS);
        }
        let e = &p.e;
        // Two pristine reads have no native writer to preserve. Keep their
        // ordinary upload and freshness checks rather than revive a CPU copy.
        if !e.native_made
            && !e.prior_shape_wrote
            && p.rows.attempted.is_empty()
            && p.rows.recorded.is_empty()
            && p.rows.refused.is_empty()
        {
            return Ok(color);
        }
        // Preflight and refill ran against the active color, so require an
        // exact plain depth layout, no pending transfers, and a current full
        // write of every requested cell before switching images.
        let view_supported = match s.dim {
            Dim::D2 | Dim::D2Array => true,
            // The normal sampled depth path supports cube targets. Reuse a
            // parked cube only when its native backing already has the flag.
            Dim::Cube | Dim::CubeArray => e.made == Made::Depth && e.cube_ok,
            _ => false,
        };
        if s.view_layers == 0
            || !view_supported
            || s.samples != 1
            || s.dcc
            || e.aspect != vk::ImageAspectFlags::DEPTH
            || e.stencil.is_some()
            || e.touched != self.contents.frame_no
            || e.layers != s.layers
            || e.stale
            || e.incomplete
            || e.compressed()
            || e.any_created_holes()
            || e.prior_shape_wrote
            || !e.pending.is_empty()
            || !e.deferred.is_empty()
            || e.sparse.is_some()
            || e.dense.is_some()
            || !e.device_value.is_empty()
            || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
            || !p.rows.refused.is_empty()
            || !p.rows.dropped.is_empty()
            || self.refills.refill.stale.contains_key(&base)
        {
            return Err(name::SURFACE_ALIAS);
        }
        e.check_texture_plane(DsPlane::Depth, s, false)?;
        let level_end = s.base_level.checked_add(s.view_levels).ok_or(name::SURFACE_ALIAS)?;
        if level_end > e.levels || s.base_level == level_end {
            return Err(name::SURFACE_ALIAS);
        }
        for level in s.base_level..level_end {
            for layer in layer_span((s.base_layer, s.view_layers)) {
                let key = (base, level, layer);
                let full = p
                    .rows
                    .cover
                    .binary_search_by_key(&key, |row| row.0)
                    .is_ok_and(|i| p.rows.cover[i].1.is_full());
                let owned = e.cell_span(level, layer).is_some_and(|(start, end)| {
                    start < end
                        && self.contents.ledger.homes.all_of(start, end, |home| {
                            *home == Home::Cell { base, level, layer }
                        })
                });
                if !full || !owned || p.rows.recorded.binary_search(&key).is_err() {
                    return Err(name::SURFACE_ALIAS);
                }
            }
        }
        Ok(depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::images::tests::refill::{entry, layout_of};
    use std::mem::ManuallyDrop;

    const BASE: u64 = 0x400000;
    const TWIN: vk::Format = vk::Format::D32_SFLOAT;

    fn request(family: Family) -> AskedShape {
        AskedShape {
            family,
            stencil: false,
            plane_of_held: false,
            write: false,
        }
    }

    fn switched(layers_written: u32) -> (ManuallyDrop<NativeImages>, TextureSpec) {
        let words = [
            (BASE >> 8) as u32,
            (22 << 20) | (3 << 30),
            15 | (63 << 14) | (1 << 31),
            0xfac | (24 << 20) | (13 << 28),
            3,
            0,
            0,
            0,
        ];
        let spec = texture_spec(&words).unwrap();
        (switched_spec(&spec, layers_written, false), spec)
    }

    fn switched_spec(
        spec: &TextureSpec,
        layers_written: u32,
        cube_ok: bool,
    ) -> ManuallyDrop<NativeImages> {
        let mut store = ManuallyDrop::new(NativeImages::new());
        let mut depth = entry(
            BASE,
            spec.layout.clone().unwrap(),
            TWIN,
            Made::Depth,
            1,
            spec.layers,
        );
        depth.cube_ok = cube_ok;
        store.surf_insert(BASE, depth);
        store.mark_written_levels(BASE, 0, 0, (0, layers_written));
        let alternate = entry(
            BASE,
            layout_of(27, 56, 128, 128, 1, 1),
            vk::Format::R8G8B8A8_UNORM,
            Made::Texture,
            1,
            1,
        );
        let ask = AskedShape {
            write: true,
            ..request(family_of(&alternate))
        };
        assert_eq!(store.reshape(BASE, &ask), Ok(Some(true)));
        store.surf_insert(BASE, alternate);
        store
    }

    #[test]
    fn parked_compare_restores_only_the_complete_current_array() {
        let (mut store, spec) = switched(4);
        let (held, parked) = store.reshape_facts(BASE).unwrap();
        assert_eq!(
            reshape_of(&held, &request(family_of_spec(&spec)), &parked),
            Reshape::New { unproven: false }
        );
        assert_eq!(
            store.parked_compare_family(&spec, None),
            Ok(family_of_spec(&spec))
        );
        let selected = store.parked_compare_family(&spec, Some(TWIN)).unwrap();
        assert_eq!(selected.format, TWIN);
        assert_eq!(store.reshape(BASE, &request(selected)), Ok(None));
        assert_eq!(store.active.surfaces[&BASE].format, TWIN);
        assert!((0..4).all(|y| store.contents.ledger.cover_full(&(BASE, 0, y))));
        store.active.surfaces.clear();
        store.contents.parked.clear();
        drop(ManuallyDrop::into_inner(store));
    }

    #[test]
    fn parked_compare_restores_complete_native_cube_views() {
        for (faces, dim) in [(6, Dim::Cube), (12, Dim::CubeArray)] {
            let words = [
                (BASE >> 8) as u32,
                (22 << 20) | (3 << 30),
                15 | (63 << 14) | (1 << 31),
                0xfac | (24 << 20) | (11 << 28),
                faces - 1,
                0,
                0,
                0,
            ];
            let spec = texture_spec(&words).unwrap();
            assert_eq!(spec.dim, dim);
            assert_eq!((spec.base_layer, spec.view_layers), (0, faces));
            for (count, cube_ok) in [(faces, false), (faces - 1, true), (faces, true)] {
                let mut store = switched_spec(&spec, count, cube_ok);
                let selected = store.parked_compare_family(&spec, Some(TWIN));
                if count == faces && cube_ok {
                    let selected = selected.unwrap();
                    assert_eq!(selected.format, TWIN);
                    assert_eq!(store.reshape(BASE, &request(selected)), Ok(None));
                    let e = &store.active.surfaces[&BASE];
                    assert!(e.cube_ok);
                    assert_eq!(e.check_texture_plane(DsPlane::Depth, &spec, false), Ok(()));
                    assert!(
                        (0..faces).all(|face| store.contents.ledger.cover_full(&(BASE, 0, face)))
                    );
                } else {
                    assert_eq!(selected, Err(name::SURFACE_ALIAS));
                    assert_eq!(
                        store.active.surfaces[&BASE].format,
                        vk::Format::R8G8B8A8_UNORM
                    );
                }
                store.active.surfaces.clear();
                store.contents.parked.clear();
                drop(ManuallyDrop::into_inner(store));
            }
        }
    }

    #[test]
    fn parked_compare_refuses_the_shadowed_four_layer_comparison() {
        // First live comparison view and alternate RGBA16F allocation.
        let words = [
            0x10c97b00, 0xc1600000, 0x00ffc0ff, 0xd1800924, 3, 0x00700000, 0, 0,
        ];
        let uses = ImageUses {
            compared: true,
            other: true,
            forms: 2048,
            ..Default::default()
        };
        let spec = texture_spec_for(&words, uses).unwrap();
        let base = spec.t.base;
        let color = texture_spec(&[
            0x10c97b00, 0xc4700000, 0x00b3c13f, 0x91b00fac, 0, 0x00700000, 0, 0,
        ])
        .unwrap();
        let mut store = ManuallyDrop::new(NativeImages::new());
        let depth = entry(base, spec.layout.clone().unwrap(), TWIN, Made::Depth, 1, 4);
        let alternate = entry(
            base,
            color.layout.clone().unwrap(),
            color.format,
            Made::Texture,
            1,
            1,
        );
        assert_eq!(depth.range, Some((base, 0x1000000)));
        assert_eq!(alternate.range, Some((base, 0x780000)));
        store.surf_insert(base, depth);
        let other = AskedShape {
            write: true,
            ..request(family_of(&alternate))
        };
        assert_eq!(store.reshape(base, &other), Ok(Some(false)));
        store.surf_insert(base, alternate);
        store.mark_written_levels(base, 0, 0, (0, 1));
        assert!(store.contents.ledger.cover_full(&(base, 0, 0)));
        store.shadow_parked(base, base + 0x780000);
        let p = &store.contents.parked[&base][0];
        assert!(
            p.shadowed
                && p.rows.attempted.is_empty()
                && p.rows.recorded.is_empty()
                && p.rows.refused.is_empty()
        );
        let selected = store.parked_compare_family(&spec, Some(TWIN)).unwrap();
        assert_eq!(selected.format, TWIN);
        let (held, parked) = store.reshape_facts(base).unwrap();
        assert_eq!(
            reshape_of(&held, &request(selected), &parked),
            Reshape::Refuse
        );
        assert_eq!(
            store.active.surfaces[&base].format,
            vk::Format::R16G16B16A16_SFLOAT
        );
        store.active.surfaces.clear();
        store.contents.parked.clear();
        drop(ManuallyDrop::into_inner(store));
    }

    #[test]
    fn parked_compare_rejects_a_missing_layer_and_a_newer_home() {
        for count in [3, 4] {
            let (mut store, spec) = switched(count);
            if count == 4 {
                let (start, _) = store.contents.parked[&BASE][0].e.cell_span(0, 0).unwrap();
                store
                    .contents
                    .ledger
                    .homes
                    .put(start, start + 1, Home::Arena, 99);
            }
            assert_eq!(
                store.parked_compare_family(&spec, Some(TWIN)),
                Err(name::SURFACE_ALIAS)
            );
            store.active.surfaces.clear();
            store.contents.parked.clear();
            drop(ManuallyDrop::into_inner(store));
        }
    }

    #[test]
    fn parked_compare_preserves_color_on_shadow_or_failed_writer() {
        for shadow in [false, true] {
            let (mut store, spec) = switched(4);
            if shadow {
                store.shadow_parked(BASE, BASE + 1);
            } else {
                store.contents.ledger.refuse_levels(BASE, 0, 0, (0, 1));
            }
            let selected = store.parked_compare_family(&spec, Some(TWIN)).unwrap();
            let (held, parked) = store.reshape_facts(BASE).unwrap();
            assert_eq!(
                reshape_of(&held, &request(selected), &parked),
                Reshape::Refuse
            );
            assert_eq!(
                store.active.surfaces[&BASE].format,
                vk::Format::R8G8B8A8_UNORM
            );
            store.active.surfaces.clear();
            store.contents.parked.clear();
            drop(ManuallyDrop::into_inner(store));
        }
    }

    /// A cell of a sparse parked depth image whose bytes are all in blocks with no memory is the device's value: nothing for the history to
    /// find, and the comparison view stands. A cell with bytes that are neither bound to a version nor the device's value still refuses.
    #[test]
    fn parked_compare_takes_the_devices_value_for_a_cell_of_unbound_blocks_and_refuses_any_other_hole() {
        use crate::gpu::native_frame::compute::At;
        use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
        use crate::gpu::native_frame::resource::{Batch, Operation, Timeline};
        use ash::vk::Handle;
        use std::sync::Arc;
        let base = 0x400000;
        let extent = vk::Extent3D { width: 1024, height: 1024, depth: 1 };
        let layout = Arc::new(NativeLayout::for_game(&SurfaceDesc {
            sw_mode: 27, format: 22, width: 1024, height: 1024, levels: 1, slices: 2, linear_pitch: None,
        }).unwrap());
        let stride = layout.slice_size;
        let aspect = vk::ImageAspectFlags::DEPTH;
        let surface = Surface {
            base, image: vk::Image::from_raw(1), view: vk::ImageView::from_raw(1), format: TWIN, extent, aspect, image_aspect: aspect,
        };
        let mut store = ManuallyDrop::new(NativeImages::new());
        let id = store.resource_history().register(surface.image, None, Arc::new(history::ImageLayout {
            format: TWIN, aspect, extent, layers: 2, samples: 1, stride, layout, plane: GuestRange { base, len: stride * 2 },
            metadata: Arc::from([]),
        })).unwrap();
        store.bind_resource_view(id, surface).unwrap();
        let op = Operation {
            at: At { queue: 0, submit: 1, seq: 1, packet: 1 }, batch: Batch { timeline: Timeline::Queue(0), value: 1 },
            recording: 1, ordinal: 0,
        };
        let access = history::Access::Gpu { op, usage: Use::Read };
        let view = Span { base, lo: 0, hi: 0, first: 0, count: 1 };
        let cell = NativeImages::<NoDiag>::resource_cell_bytes(store.image_content_history().layout(id, aspect).unwrap(), 0, 0).unwrap();
        let check = |device: &[GuestRange]| NativeImages::<NoDiag>::check_parked_depth_compare(
            store.image_content_history(), None, id, surface, view, &[], device, None, access, false, &mut |_, _| Ok(()));
        assert_eq!(check(&[cell]), Ok(history::ViewDecision::Restore(id)));
        // The same cell with no device range, or with a range over only part of it, has bytes no version holds.
        assert!(check(&[]).is_err());
        assert!(check(&[GuestRange { base: cell.base, len: cell.len / 2 }]).is_err());
        // A range over bytes outside the cell changes nothing.
        assert!(check(&[GuestRange { base: cell.base + cell.len, len: 0x1_0000 }]).is_err());
        drop(ManuallyDrop::into_inner(store));
    }
}
