//! Alternate read-only views of a current plain image. Match guest addressing
//! before sharing the image's Vulkan storage or its subresource write proofs.
use super::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    pub(in crate::gpu::native_frame::images) fn declared_texture_alias(
        &self,
        s: &TextureSpec,
        write: bool,
        uses: ImageUses,
    ) -> Option<Family> {
        self.texture_alias_plan(s, write, uses, false)
            .map(|(family, _)| family)
    }

    pub(in crate::gpu::native_frame::images) fn may_remake_texture_alias(
        &self,
        s: &TextureSpec,
        write: bool,
        uses: ImageUses,
    ) -> bool {
        self.texture_alias_plan(s, write, uses, true)
            .is_some_and(|(_, remake)| remake.is_some())
    }

    /// A read through the other format of the held colour image's sRGB pair, at the held image's own guest addressing, of a
    /// cell whose latest writer was refused or skipped (the ledger's `refused` rows, which a recorded write clears): the pair's
    /// texels are the held image's bytes, so the read is `read_before_write` under that writer and the held image keeps the
    /// base. Else `reshape_of` parks it and makes a second image of unproven contents (`Reshape::New`), which loses the writer
    /// as the root and makes each later read of the held format `surface_alias_mismatch` (pm11gi layers77 L3159, L3193).
    /// Cost: a few comparisons and set lookups per read of another shape.
    pub(in crate::gpu::native_frame::images) fn twin_view_refusal(
        &self,
        s: &TextureSpec,
        write: bool,
        uses: ImageUses,
    ) -> Option<&'static str> {
        if write || uses.store || uses.compared || s.samples != 1 {
            return None;
        }
        let b = s.t.base;
        let e = self.active.surfaces.get(&b)?;
        if e.aspect != vk::ImageAspectFlags::COLOR
            || e.stencil.is_some()
            || e.layers != s.layers
            || e.touched != self.contents.frame_no
        {
            return None;
        }
        let held = family_of(e);
        let requested = family_of_spec(s);
        if held.format == s.format
            || (srgb_twin(held.format) != Some(s.format)
                && srgbpair::unorm_couple_of(held.format) != Some(s.format))
            || (Family { format: s.format, ..held }) != requested
            || !upload::same_addressing(&held, &requested)
        {
            return None;
        }
        let ledger = &self.contents.ledger;
        let (lo, hi) = read_levels(&s.t, uses, false);
        let layers = (s.base_layer, s.view_layers);
        (lo..=hi)
            .any(|mip| layer_span(layers).any(|layer| ledger.refused.contains(&(b, mip, layer))))
            .then_some(hole::READ_BEFORE_WRITE)
    }

    pub(in crate::gpu::native_frame::images) fn resolve_texture_alias(
        &mut self,
        io: &mut Io<'_>,
        s: &TextureSpec,
        write: bool,
        uses: ImageUses,
    ) -> Option<Family> {
        let (family, remake) = self.texture_alias_plan(s, write, uses, true)?;
        let format = match remake {
            None => return Some(family),
            Some(srgbpair::Want::Srgb) => self.degamma_held_view(io, s.t.base, family.format),
            Some(srgbpair::Want::Unorm) => self.unorm_held_view(io, s.t.base, family.format),
        };
        (format.ok()? == s.format).then_some(family)
    }

    fn texture_alias_plan(
        &self,
        s: &TextureSpec,
        write: bool,
        uses: ImageUses,
        allow_remake: bool,
    ) -> Option<(Family, Option<srgbpair::Want>)> {
        if write
            || uses.store
            || uses.compared
            || uses.degamma
            || uses.skip
            || uses.other
            || !matches!(s.dim, Dim::D2 | Dim::D2Array)
            || s.samples != 1
            || s.dcc
        {
            return None;
        }
        let b = s.t.base;
        let e = self.active.surfaces.get(&b)?;
        if e.aspect != vk::ImageAspectFlags::COLOR
            || e.stencil.is_some()
            || e.layers != s.layers
            || e.levels < s.levels
            || e.touched != self.contents.frame_no
            || e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd))
            || e.compressed()
            || e.stale
            || e.incomplete
            || e.prior_shape_wrote
            || e.any_created_holes()
            || !e.device_value.is_empty()
        {
            return None;
        }
        let held = family_of(e);
        let requested = family_of_spec(s);
        if held == requested {
            return None;
        }
        let pair_kind = if srgb_twin(held.format) == Some(s.format) {
            Some(srgbpair::Want::Srgb)
        } else if srgbpair::unorm_couple_of(held.format) == Some(s.format) {
            Some(srgbpair::Want::Unorm)
        } else {
            None
        };
        let declared = srgbpair::sampled_view_declared(held.format, e.srgb_pair, s.format);
        let prt = e.sparse.is_some() || e.dense.is_some();
        if prt && (!declared
            || srgbpair::byte_sample_format(held.format, e.volume, e.layers, e.levels) != Some(s.format))
        {
            return None;
        }
        let remake = if declared {
            None
        } else if allow_remake
            && e.srgb_pair.is_none()
            && crate::gpu::vk::try_ctx().is_some()
            && crate::gpu::vk::image_format_list()
        {
            Some(pair_kind?)
        } else {
            return None;
        };

        // Keep the existing one-cell rules for other declared pairs. The
        // broader view applies to ordinary color formats and the sRGB twin.
        let plain = format_table::color(s.format).is_some_and(|f| !f.compressed());
        if !plain && remake.is_some() {
            return None;
        }
        if (!plain || (held.format != s.format && pair_kind.is_none()))
            && (s.dim != Dim::D2 || (s.levels, s.layers) != (1, 1))
        {
            return None;
        }
        // A sample whose four selects are all constants returns them whatever
        // the image's size, tiling or texels are (`constant_selects`), so the
        // held image only has to give the view its declared format.
        let contents_free = declared && plain && uses.sample
            && (e.levels, e.layers, s.levels, s.layers) == (1, 1, 1, 1)
            && s.dim == Dim::D2 && !e.volume
            && srgbpair::byte_sample_format(held.format, false, 1, 1) == Some(s.format)
            && !uses.gather
            && !uses.fetch
            && !uses.prt_tfe
            && constant_selects(&s.t.raw);
        if !contents_free
            && !upload::same_addressing(
                &Family {
                    levels: s.levels,
                    ..held
                },
                &requested,
            )
        {
            return None;
        }
        let a = e.layout.as_ref().ok()?;
        let v = s.layout.as_ref().ok()?;
        let bytes = v.slice_size.checked_mul(u64::from(s.layers))?;
        if !contents_free
            && (a.linear
                || v.linear
                || a.slice_size == 0
                || a.slice_size != v.slice_size
                || e.range != Some((b, bytes))
                || e.slice != Some(v.slice_size))
        {
            return None;
        }
        // A truncated mip chain changes the view's shape. It is only a view
        // of the held image if the requested chain uses the same guest bytes.
        if !contents_free
            && e.levels != s.levels
            && (s.layers != 1
                || v.mips.len() != s.levels as usize
                || (0..v.mips.len()).any(|mip| {
                    let held = a.device_words(mip, 0, 0, a.slice_size);
                    held.is_none() || held != v.device_words(mip, 0, 0, v.slice_size)
                }))
        {
            return None;
        }

        // The view uses existing cells. An optional remake copies all held
        // cells, so it needs proof of all of them before recording the copy.
        let (levels, layers) = if remake.is_some() {
            ((0, e.levels - 1), (0, e.layers))
        } else {
            (
                read_levels(&s.t, uses, false),
                (s.base_layer, s.view_layers),
            )
        };
        let ledger = &self.contents.ledger;
        // The PRT byte view covers the only cell and uses the same native image.
        // A partial map or a writer over only part of the cell is still refused.
        if prt && (!ledger.cover_full(&(b, 0, 0))
            || e.dense.as_ref().is_some_and(|dense| !dense.spans.is_empty())
            || e.sparse.is_some_and(|id| self.sparse.record(id).is_none_or(|record| {
                record.image != e.image || record.units.is_empty()
                    || record.units.iter().any(|unit| unit.1 != sparse::Residency::Resident)
            })))
        {
            return None;
        }
        if self.refill_view_owed(b, levels, layers)
            || (levels.0..=levels.1).any(|mip| {
                layer_span(layers).any(|layer| {
                    let key = (b, mip, layer);
                    !ledger.recorded.contains(&key) || ledger.refused.contains(&key)
                })
            })
            || self
                .unproven_view(b, b, levels.0, levels.1, layers)
                .is_some()
        {
            return None;
        }
        Some((held, remake))
    }
}

/// Whether every DST_SEL of the T# (w3 bits 11:0, RDNA2 ISA Table 45) is SEL_0
/// or SEL_1: a constant whatever the memory holds. 2 (`SQ_SEL_N_BC_1`) depends
/// on the border and 3 is reserved, so neither is taken.
fn constant_selects(raw: &[u32; 8]) -> bool {
    (0..4).all(|i| (raw[3] >> (3 * i)) & 7 <= 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::images::tests::refill::{Arn, entry};
    use crate::gpu::native_frame::issue::seam::{
        LevelReach,
        fakes::{HoleList, NoteRecorder},
    };

    #[test]
    fn declared_texture_alias_keeps_the_writer_and_requires_a_current_declared_view() {
        for (from, id) in [
            (vk::Format::R8G8B8A8_UNORM, 130u32),
            (vk::Format::R8G8B8A8_SRGB, 56u32),
            (vk::Format::R8_UINT, 1u32),
            (vk::Format::R8G8_UINT, 14u32),
        ] {
            let words = [
                0x00100000,
                (id << 20) | (3 << 30),
                127 | (511 << 14) | (1 << 31),
                match from {
                    vk::Format::R8_UINT => 0x90500204,
                    vk::Format::R8G8_UINT => 0x9050022c,
                    _ => 0x90900fac,
                },
                0,
                0,
                0,
                0,
            ];
            let uses = ImageUses {
                sample: true,
                ..Default::default()
            };
            let spec = texture_spec_view(&words, false, uses, false).unwrap();
            let base = spec.t.base;
            let layout = spec.layout.as_ref().unwrap().clone();
            let arena = Arn::new(base, layout.slice_size as usize);
            let mut held = entry(base, layout, from, Made::Color, 1, 1);
            let c = spec.swizzle;
            let key = ViewKey {
                ty: vk::ImageViewType::TYPE_2D.as_raw(),
                format: spec.format.as_raw(),
                aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                comps: [c.r.as_raw(), c.g.as_raw(), c.b.as_raw(), c.a.as_raw()],
                levels: (0, 1),
                layers: (0, 1),
                min_lod: 0,
                slices: (0, 0),
                purpose: Purpose::Sampled,
            };
            held.srgb_pair = if matches!(from, vk::Format::R8_UINT | vk::Format::R8G8_UINT) {
                srgbpair::byte_sample_format(from, false, 1, 1)
            } else {
                Some(spec.format)
            };
            assert_eq!(held.srgb_pair, Some(spec.format));
            assert!(view_format_declared(&held, &key, spec.format));
            held.views.insert(key, vk::ImageView::null());
            let mut store = NativeImages::new();
            store.refills.transfer_caps = Some(TransferCaps::default());
            held.touched = store.contents.frame_no;
            store.surf_insert(base, held);
            store.mark_written_levels(base, 0, 0, (0, 1));
            // The old reshape predicate rejects even this explicitly declared pair.
            let (h, p) = store.reshape_facts(base).unwrap();
            let ask = AskedShape {
                family: family_of_spec(&spec),
                stencil: false,
                plane_of_held: false,
                write: false,
            };
            assert_eq!(reshape_of(&h, &ask, &p), Reshape::Refuse);
            assert_eq!(
                store.declared_texture_alias(&spec, false, uses),
                Some(h.family)
            );
            assert_eq!(store.declared_texture_alias(&spec, true, uses), None);
            assert!(store.survey_texture(&words, false, uses).is_empty());
            let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
            let mut io = Io {
                arena: &arena,
                rec: &mut rec,
                holes: &mut holes,
            };
            let view = store
                .texture_surface(&mut io, &words, false, uses, None, None)
                .unwrap();
            assert_eq!(view.format, spec.format);
            assert_eq!(store.active.surfaces[&base].format, from);
            assert!(store.active.surfaces[&base].last.is_none());
            assert!(store.contents.ledger.recorded.contains(&(base, 0, 0)));
            assert!(store.contents.parked.is_empty());
            store.contents.ledger.refused.insert((base, 0, 0));
            assert_eq!(store.declared_texture_alias(&spec, false, uses), None);
            store.contents.ledger.refused.remove(&(base, 0, 0));
            store.active.surfaces.get_mut(&base).unwrap().sw_mode += 1;
            assert_eq!(store.declared_texture_alias(&spec, false, uses), None);
            let e = store.active.surfaces.get_mut(&base).unwrap();
            e.sw_mode -= 1;
            e.srgb_pair = Some(vk::Format::R32_UINT);
            assert_eq!(
                store.survey_texture(&words, false, uses),
                vec![name::SURFACE_ALIAS]
            );
            assert_eq!(
                store
                    .texture_surface(&mut io, &words, false, uses, None, None)
                    .err(),
                Some(name::SURFACE_ALIAS)
            );
            store.active.surfaces.clear();
        }
    }

    #[test]
    fn prt_byte_alias_requires_declared_format_and_wholly_current_residency() {
        check_prt_byte_alias(vk::Format::R8_UINT, [0x11d550a0, 0xc0100000, 0x021bc3bf, 0x90500204, 0, 0x00700000, 0, 0]);
    }

    #[test]
    fn prt_rg8_alias_requires_declared_format_and_wholly_current_residency() {
        check_prt_byte_alias(vk::Format::R8G8_UINT, [0x11d55020, 0xc0e00000, 0x010dc1df, 0x9050022c, 0, 0x00700000, 0, 0]);
    }

    fn check_prt_byte_alias(from: vk::Format, words: [u32; 8]) {
        use crate::gpu::native_frame::images::sparse::{FormatSparse, Part, Residency, Tail, make::SparseRecord, units::LevelMask};
        let uses = ImageUses { sample: true, reach: LevelReach::WHOLE, ..Default::default() };
        let spec = texture_spec_view(&words, false, uses, false).unwrap();
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap().clone();
        let held = entry(base, layout.clone(), from, Made::Texture, 1, 1);
        let family = family_of(&held);
        let mut store = NativeImages::new();
        let dense = sparse::dense::Dense {
            fallback: name::PRT_SPARSE_FORMAT_UNSUPPORTED, base, slice: layout.slice_size, layers: 1,
            lo: 0, hi: layout.slice_size, view: None, mips: 0..1, spans: Vec::new(), depth_runs: None,
        };
        store.surf_insert(base, Entry { dense: Some(dense), ..held });
        store.mark_written_levels(base, 0, 0, (0, 1));
        let result = |store: &NativeImages| store.declared_texture_alias(&spec, false, uses);
        assert_eq!(result(&store), None);
        let pair = srgbpair::byte_sample_format(from, false, 1, 1);
        assert_eq!(pair, Some(spec.format));
        store.active.surfaces.get_mut(&base).unwrap().srgb_pair = pair;
        assert_eq!(result(&store), Some(family));
        assert!(store.survey_texture(&words, false, uses).is_empty());
        store.active.surfaces.get_mut(&base).unwrap().dense.as_mut().unwrap().spans.push((base, base + 0x10000));
        assert_eq!(result(&store), None);

        let fs = FormatSparse { granularity: [256, 256, 1], flags: vk::SparseImageFormatFlags::empty(),
            first_tail_lod: 0, tail_size: layout.slice_size, tail_offset: 0, tail_stride: layout.slice_size };
        let units = vec![(Part::Tail(Tail { layer: 0 }), Residency::Resident)];
        let id = store.sparse.next_id();
        let e = store.active.surfaces.get_mut(&base).unwrap();
        e.dense = None;
        e.sparse = Some(id);
        assert_eq!(result(&store), None);
        let image = store.active.surfaces[&base].image;
        store.sparse.insert(id, SparseRecord { image, fs, block_bytes: 0x10000, memory_type_bits: 1,
            levels: 1, layers: 1, compressed: false, block_mode: false,
            geom: sparse::units::LevelGeom::of(&layout), extra: Default::default(), stencil: None,
            mask: LevelMask::of(&units, 1, 1, &fs), units, view: None });
        assert_eq!(result(&store), Some(family));
        assert!(store.survey_texture(&words, false, uses).is_empty());
        store.sparse.records.get_mut(&id).unwrap().units[0].1 = Residency::NonResident;
        assert_eq!(result(&store), None);
        store.sparse.records.get_mut(&id).unwrap().units[0].1 = Residency::Resident;
        store.contents.ledger.refused.insert((base, 0, 0));
        assert_eq!(result(&store), None);
        store.contents.ledger.refused.remove(&(base, 0, 0));
        store.active.surfaces.get_mut(&base).unwrap().prior_shape_wrote = true;
        assert_eq!(result(&store), None);
        store.active.surfaces.clear();
        store.sparse.take(id);
    }

    #[test]
    fn mip_chain_alias_uses_only_the_proven_mip_a_load_reaches() {
        // A mip-chain load through UNORM with a same-layout sRGB producer.
        let mut words = [
            0x00100000, 0xc3800000, 0x01ffc1ff, 0x91bb0fac, 0, 0x007000b0, 0, 0,
        ];
        let uses = ImageUses {
            fetch: true,
            reach: LevelReach::BASE,
            ..Default::default()
        };
        let spec = texture_spec_view(&words, false, uses, false).unwrap();
        assert_eq!(
            (spec.format, spec.levels, spec.layers),
            (vk::Format::R8G8B8A8_UNORM, 12, 1)
        );
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap().clone();
        let mut held = entry(
            base,
            layout,
            vk::Format::R8G8B8A8_SRGB,
            Made::Texture,
            12,
            1,
        );
        let key = ViewKey {
            ty: vk::ImageViewType::TYPE_2D.as_raw(),
            format: spec.format.as_raw(),
            aspect: vk::ImageAspectFlags::COLOR.as_raw(),
            comps: [
                spec.swizzle.r.as_raw(),
                spec.swizzle.g.as_raw(),
                spec.swizzle.b.as_raw(),
                spec.swizzle.a.as_raw(),
            ],
            levels: (0, 12),
            layers: (0, 1),
            min_lod: 0,
            slices: (0, 0),
            purpose: Purpose::Sampled,
        };
        held.srgb_pair = Some(spec.format);
        held.views.insert(key, vk::ImageView::null());
        let mut store = NativeImages::new();
        store.refills.transfer_caps = Some(TransferCaps::default());
        store.surf_insert(base, held);
        let family = family_of(&store.active.surfaces[&base]);
        let ask = AskedShape {
            family: family_of_spec(&spec),
            stencil: false,
            plane_of_held: false,
            write: false,
        };
        store.mark_written_levels(base, 0, 0, (0, 1));
        let (h, parked) = store.reshape_facts(base).unwrap();
        assert_eq!(reshape_of(&h, &ask, &parked), Reshape::Refuse);
        store.contents.ledger.refused.insert((base, 1, 0));
        assert_eq!(
            store.declared_texture_alias(&spec, false, uses),
            Some(family)
        );
        assert!(store.survey_texture(&words, false, uses).is_empty());
        let arena = Arn::new(base, 1);
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        let mut io = Io {
            arena: &arena,
            rec: &mut rec,
            holes: &mut holes,
        };
        let view = store
            .texture_surface(&mut io, &words, false, uses, None, None)
            .unwrap();
        assert_eq!(view.format, spec.format);
        assert_eq!(view.extent.width, 2048);
        assert_eq!(family_of(&store.active.surfaces[&base]), family);
        assert!(store.contents.parked.is_empty());

        let whole = ImageUses {
            reach: LevelReach::WHOLE,
            ..uses
        };
        assert_eq!(store.declared_texture_alias(&spec, false, whole), None);
        words[3] |= 1 << 12;
        let mip_one = texture_spec_view(&words, false, uses, false).unwrap();
        assert_eq!(mip_one.base_level, 1);
        assert_eq!(store.declared_texture_alias(&mip_one, false, uses), None);
        store
            .active
            .surfaces
            .get_mut(&base)
            .unwrap()
            .prior_shape_wrote = true;
        assert_eq!(store.declared_texture_alias(&spec, false, uses), None);
        store.active.surfaces.clear();
    }

    #[test]
    fn shorter_mip_chain_view_requires_identical_guest_addresses() {
        let mut words = [
            0x00100000,
            0xc3800000,
            15 | (63 << 14),
            0x91b10fac,
            0,
            0x00700010,
            0,
            0,
        ];
        let uses = ImageUses {
            fetch: true,
            reach: LevelReach::BASE,
            ..Default::default()
        };
        let read = |w: &[u32; 8]| texture_spec_view(w, false, uses, false).unwrap();
        let asked = read(&words);
        assert_eq!((asked.t.width, asked.t.height, asked.levels), (64, 64, 2));
        words[3] += 1 << 16;
        words[5] += 1 << 4;
        let held = read(&words);
        assert_eq!((held.t.width, held.t.height, held.levels), (64, 64, 3));

        let base = held.t.base;
        let layout = held.layout.as_ref().unwrap().clone();
        let mut store = NativeImages::new();
        store.surf_insert(
            base,
            entry(base, layout, held.format, Made::Texture, held.levels, 1),
        );
        store.mark_written_levels(base, 0, 0, (0, 1));
        let family = family_of(&store.active.surfaces[&base]);
        assert_ne!(family_of_spec(&asked), family);
        assert_eq!(
            store.declared_texture_alias(&asked, false, uses),
            Some(family)
        );

        // Simulate the shorter chain placing mip zero somewhere else within
        // the same allocation. Its byte count and texel size still match.
        let mut moved = asked;
        moved.layout.as_mut().unwrap().mips[0].tail = None;
        assert_eq!(store.declared_texture_alias(&moved, false, uses), None);
        store.active.surfaces.clear();
    }

    #[test]
    fn constant_select_sample_reads_a_declared_byte_view_without_its_texels() {
        // pm11ci L3296: a 1x1 R8_UNORM T# whose four selects are SEL_1, at the
        // base of a full 3840x2160 R8_UINT image a recorded writer made.
        let live = [0x11d4a0a0, 0x00100000, 0, 0x90500249, 0, 0x00700000, 0, 0];
        let full = [0x11d4a0a0, 0xc0100000, 0x021bc3bf, 0x90500204, 0, 0x00700000, 0, 0];
        let uses = ImageUses { sample: true, reach: LevelReach::WHOLE, ..Default::default() };
        let ask = texture_spec_view(&live, false, uses, false).unwrap();
        assert_eq!((ask.t.width, ask.t.height, ask.format), (1, 1, vk::Format::R8_UNORM));
        let base = ask.t.base;
        let layout = texture_spec_view(&full, false, uses, false).unwrap().layout.unwrap();
        let mut held = entry(base, layout, vk::Format::R8_UINT, Made::Texture, 1, 1);
        held.srgb_pair = srgbpair::byte_sample_format(vk::Format::R8_UINT, false, 1, 1);
        assert_eq!(held.srgb_pair, Some(vk::Format::R8_UNORM));
        let mut store = NativeImages::new();
        store.refills.transfer_caps = Some(TransferCaps::default());
        held.touched = store.contents.frame_no;
        store.surf_insert(base, held);
        store.mark_written_levels(base, 0, 0, (0, 1));
        let family = family_of(&store.active.surfaces[&base]);
        assert_eq!((family.width, family.height), (3840, 2160));
        // The original condition: another shape over a recorded writer.
        let (h, p) = store.reshape_facts(base).unwrap();
        let asked = AskedShape { family: family_of_spec(&ask), stencil: false, plane_of_held: false, write: false };
        assert_eq!(reshape_of(&h, &asked, &p), Reshape::Refuse);
        assert_eq!(store.declared_texture_alias(&ask, false, uses), Some(family));
        assert!(store.survey_texture(&live, false, uses).is_empty());
        // Must change nothing: a texel select, N_BC_1, the reserved select.
        let with = |w3: u32| {
            let mut w = live;
            w[3] = w3;
            w
        };
        for w in [with(0x90500204), with(0x90500492), with(0x905006db)] {
            let s = texture_spec_view(&w, false, uses, false).unwrap();
            assert_eq!(store.declared_texture_alias(&s, false, uses), None);
            assert!(store.survey_texture(&w, false, uses).contains(&name::SURFACE_ALIAS));
        }
        // Nor a gather, a fetch, TFE, a store, a refused row or an undeclared view.
        for u in [ImageUses { gather: true, ..uses }, ImageUses { fetch: true, ..uses }, ImageUses { prt_tfe: true, ..uses }] {
            assert_eq!(store.declared_texture_alias(&ask, false, u), None);
        }
        assert_eq!(store.declared_texture_alias(&ask, true, uses), None);
        store.contents.ledger.refused.insert((base, 0, 0));
        assert_eq!(store.declared_texture_alias(&ask, false, uses), None);
        store.contents.ledger.refused.remove(&(base, 0, 0));
        store.active.surfaces.get_mut(&base).unwrap().srgb_pair = None;
        assert_eq!(store.declared_texture_alias(&ask, false, uses), None);
        store.active.surfaces.clear();
    }

    #[test]
    fn srgb_pair_read_of_a_refused_writer_keeps_the_held_image_and_its_root() {
        // pm11gi layers77 L3159/L3193: a 2048x2048 12-level sw 27 RGBA8 chain whose writer was refused (`store_miss`), read
        // through the other format of its sRGB pair.
        let words = [0x00100000, 0xc3800000, 0x01ffc1ff, 0x91bb0fac, 0, 0x007000b0, 0, 0];
        let uses = ImageUses { fetch: true, reach: LevelReach::BASE, ..Default::default() };
        let spec = texture_spec_view(&words, false, uses, false).unwrap();
        assert_eq!((spec.format, spec.levels, spec.t.sw_mode), (vk::Format::R8G8B8A8_UNORM, 12, 27));
        let base = spec.t.base;
        let layout = spec.layout.as_ref().unwrap().clone();
        let mut store = NativeImages::new();
        store.refills.transfer_caps = Some(TransferCaps::default());
        let mut held = entry(base, layout, vk::Format::R8G8B8A8_SRGB, Made::Texture, 12, 1);
        held.touched = store.contents.frame_no;
        store.surf_insert(base, held);
        store.contents.ledger.attempted.insert((base, 0));
        store.contents.ledger.refused.insert((base, 0, 0));
        // The original condition: a second image of unproven contents.
        let ask = AskedShape { family: family_of_spec(&spec), stencil: false, plane_of_held: false, write: false };
        let (h, p) = store.reshape_facts(base).unwrap();
        assert_eq!(reshape_of(&h, &ask, &p), Reshape::New { unproven: true });
        assert_eq!(store.declared_texture_alias(&spec, false, uses), None);
        assert_eq!(store.twin_view_refusal(&spec, false, uses), Some(hole::READ_BEFORE_WRITE));
        assert_eq!(store.survey_texture(&words, false, uses), vec![hole::READ_BEFORE_WRITE]);
        let arena = Arn::new(base, 1);
        let (mut rec, mut holes) = (NoteRecorder::default(), HoleList::default());
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(
            store.texture_surface(&mut io, &words, false, uses, None, None).err(),
            Some(hole::READ_BEFORE_WRITE)
        );
        assert_eq!(store.active.surfaces[&base].format, vk::Format::R8G8B8A8_SRGB);
        assert!(store.contents.parked.is_empty());
        // Must change nothing: a store, a compare, a refused level the read does not reach, a format outside the pair, another sw mode.
        assert_eq!(store.twin_view_refusal(&spec, true, uses), None);
        assert_eq!(store.twin_view_refusal(&spec, false, ImageUses { compared: true, ..uses }), None);
        store.contents.ledger.refused.remove(&(base, 0, 0));
        store.contents.ledger.refused.insert((base, 1, 0));
        assert_eq!(store.twin_view_refusal(&spec, false, uses), None);
        store.contents.ledger.refused.insert((base, 0, 0));
        store.active.surfaces.get_mut(&base).unwrap().format = vk::Format::R8G8B8A8_UINT;
        assert_eq!(store.twin_view_refusal(&spec, false, uses), None);
        let e = store.active.surfaces.get_mut(&base).unwrap();
        e.format = vk::Format::R8G8B8A8_SRGB;
        e.sw_mode += 1;
        assert_eq!(store.twin_view_refusal(&spec, false, uses), None);
        store.active.surfaces.clear();
    }
}
