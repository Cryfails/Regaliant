use super::*;
use super::depthslice7::{plan, proof, target_regs, Probe};
use crate::gpu::native_frame::issue::{arena::Written, barrier::VkRecorder, seam::{RetireGate, fakes::{HoleList, OneRun}}};
use crate::gpu::native_frame::{lockstat, msaa};
use std::sync::Arc;

#[test]
fn depthslice8_raw_db_layout_boundaries() {
    for mode in 0..32 {
        let reason = match mode {
            24 => Ok(()),
            28 => Err("image_depth_restore_var_z_requires_rbplus"),
            0 | 1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 25 | 26 | 27 | 31 => Err("image_depth_restore_db_requires_z_swizzle"),
            _ => Err("image_depth_restore_swizzle_outside_guest_2d_mask"),
        };
        assert_eq!(depth_layout::raw_db_swizzle(mode), reason);
    }
    for mip in 0..16 {
        for max in 0..16 {
            // A 16384 x 16384 level 0 (X_MAX and Y_MAX are 14 bits) has a chain of 15 levels: the chain rule is covcb2t2m's.
            let selection = depth_target_view(mip << 26, max << 16, 0x3FFF | (0x3FFF << 16)).map(TargetView::slices);
            let expected = if mip > max { Err(name::TARGET_MIP_OUTSIDE_CHAIN) } else if max > 14 { Err(name::TARGET_MIP_CHAIN_PAST_EXTENT) } else { Ok((0, 0)) };
            assert_eq!(selection, expected);
        }
    }
    for samples in [1u32, 2, 4, 8] {
        for levels in 0..=16 {
            let expected = if levels != 1 { Err("image_depth_restore_msaa_mip_count") }
                else if samples == 1 { Err(name::IMAGE_MSAA_SAMPLES) } else { Ok(()) };
            assert_eq!(depth_layout::raw_msaa_shape(samples, levels), expected);
        }
        for vrs in 0..4 {
            let mut regs = target_regs(samples.trailing_zeros(), 3, true, 24);
            set(&mut regs, 0x28040, 3 | (samples.trailing_zeros() << 2) | (24 << 4) | (1 << 29));
            set(&mut regs, 0x28014, 0x6000);
            set(&mut regs, 0x28abc, (1 << 18) | (vrs << 19));
            let t = depth_target_spec(&regs).unwrap();
            let bind = htile_bind(&regs, &t);
            assert_eq!(bind.size.is_ok(), vrs == 0, "{samples} samples and VRS encoding {vrs}");
        }
    }
}

#[test]
fn depthslice8_d16_clear_requires_a_proved_code() {
    use crate::gpu::native_frame::metaclear;
    for code in [0, 1, 32767, 32768, 65534, 65535] {
        let value = code as f32 / 65535.0;
        let word = metaclear::htile_word(value, false);
        let result = metaclear::htile_clear(word, value.to_bits(), 0, true, vk::Format::D16_UNORM);
        if matches!(code, 0 | 65535) {
            assert_eq!(result.unwrap().depth.to_bits(), value.to_bits());
        } else {
            assert_eq!(result, Err(metaclear::name::CLEAR_INEXACT));
        }
    }
}

#[test]
fn depthslice9_d16_integer_round_trip_and_endpoint_fallback() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if let Err(why) = crate::gpu::vk::init() {
        eprintln!("depthslice8 D16 hardware skip: {why}");
        return;
    }
    let c = ctx();
    if !c.device_addresses || c.limits.standard_sample_locations == vk::FALSE {
        eprintln!("depthslice8 D16 hardware skip: BDA or standard sample locations unavailable");
        return;
    }
    const W: u32 = 257;
    const H: u32 = 129;
    let format = vk::Format::D16_UNORM;
    let uint = vk::Format::R16_UINT;
    let uint_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
    let probe_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let counts = msaaimg::sample_counts(format, msaaimg::usage_ms(true, false, false), vk::ImageCreateFlags::empty());
    let Some(samples) = [4u32, 2, 8].into_iter().find(|n| counts.contains(vk::SampleCountFlags::from_raw(*n))) else {
        eprintln!("depthslice8 D16 hardware skip: no D16 multisample attachment count");
        return;
    };
    let flag = vk::SampleCountFlags::from_raw(samples);
    let exact = crate::gpu::offer::shader_current().unwrap().report.depth_color_copy()
        && msaaimg::sample_counts(uint, uint_usage, vk::ImageCreateFlags::empty()).contains(flag);
    let mut regs = target_regs(samples.trailing_zeros(), 1, false, 24);
    set(&mut regs, 0x2801c, ((H - 1) << 16) | (W - 1));
    let t = depth_target_spec(&regs).unwrap();
    let d = proof(&t, &regs);
    let base = d.depth.range().base;
    let layout = d.depth.raw_msaa_layout(DsPlane::Depth).unwrap().msaa.unwrap();
    let mut arena = OneRun { base, bytes: vec![0; (2 * layout.slice_size) as usize], save_holes: Vec::new() };
    let value = |layer, x, y, s| if layer == 0 {
        if (x + y + s) % 2 == 0 { 0u16 } else { u16::MAX }
    } else {
        ((s * H + y) * W + x) as u16
    };
    for layer in 0..2 {
        for sample in 0..samples {
            for y in 0..H {
                for x in 0..W {
                    let at = layout.offset(layer, x, y, sample) as usize;
                    arena.bytes[at..at + 2].copy_from_slice(&value(layer, x, y, sample).to_le_bytes());
                }
            }
        }
    }
    depth_restore::prepare();
    let mut images = NativeImages::new();
    images.depth_bindings.depth_pattern = Some((msaa::depth_pattern(samples, &msaa::Locations::Standard).unwrap(), false));
    let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let mut holes = HoleList::default();
    let mut io = Io { arena: &arena, rec: &mut recorder, holes: &mut holes };
    images.create(&mut io, plan(t, d)).unwrap();
    let e = &images.active.surfaces[&base];
    let contents = e.depth_contents.as_ref().unwrap();
    assert!(!contents.missing(DsPlane::Depth, (0, 1)));
    assert_eq!(contents.missing(DsPlane::Depth, (1, 1)), !exact, "{:?}", e.pending);
    assert_eq!(e.pending.iter().any(|n| n == "image_depth_restore_unorm_precision_unproven"), !exact);
    let image = e.image;
    let depth = vk::ImageAspectFlags::DEPTH;
    let color = vk::ImageAspectFlags::COLOR;
    let patch = vk::Rect2D { offset: vk::Offset2D { x: 9, y: 9 }, extent: vk::Extent2D { width: 2, height: 3 } };
    if exact {
        // Patch a single sample with an interior code. The other samples and
        // neighbouring pixels must survive the whole-sample Vulkan copy.
        let bytes: Vec<_> = (0..8 * samples).flat_map(|_| 1u16.to_le_bytes()).collect();
        images.restore_samples_to_held(&mut io, base, &bytes, &[depth_restore::Samples {
            plane: DsPlane::Depth, layer: 1, rect: patch, offset: 0, stride: 16, mask: Some(1),
        }]).unwrap();
    }
    let read = |probe: &Probe, io: &mut Io<'_>| {
        probe.record(io.rec.cmd(), samples);
        io.rec.settle().unwrap();
    };
    let extent = vk::Extent3D { width: W, height: H, depth: 1 };
    let mut readback = None;
    if exact && msaaimg::sample_counts(uint, probe_usage, vk::ImageCreateFlags::empty()).contains(flag) {
        let (bits, _) = images.make_image(&CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D, format: uint,
            extent, mip_levels: 1, array_layers: 2, samples: flag, tiling: vk::ImageTiling::OPTIMAL,
            usage: probe_usage, initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        }, None, &None).unwrap();
        let layers = |aspect| vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(2);
        io.rec.image_use(image, depth, Use::TransferSrc);
        io.rec.image_use(bits, color, Use::TransferDst);
        let region = vk::ImageCopy::default().src_subresource(layers(depth)).dst_subresource(layers(color)).extent(extent);
        unsafe { c.device.cmd_copy_image(io.rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            bits, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]); }
        io.rec.image_use(bits, color, Use::Read);
        let probe = Probe::of(bits, uint, color, (W, H), 2, samples);
        read(&probe, &mut io);
        readback = Some((bits, probe));
    } else if exact {
        eprintln!("depthslice9 D16 integer readback hardware skip: no sampled R16_UINT at {samples}x");
    }
    io.rec.image_use(image, depth, Use::Read);
    let depth_layers = if exact { 2 } else { 1 };
    let depth_probe = Probe::of(image, format, depth, (W, H), depth_layers, samples);
    read(&depth_probe, &mut io);
    for layer in 0..depth_layers {
        for sample in 0..samples {
            for y in 0..H {
                for x in 0..W {
                    let patched = layer == 1 && sample == 0 && (9..11).contains(&x) && (9..12).contains(&y);
                    let expected = if patched { 1 } else { value(layer, x, y, sample) };
                    let i = (((layer * samples + sample) * H + y) * W + x) as usize;
                    let actual = f32::from_bits(depth_probe.words()[i]);
                    assert_eq!((actual * 65535.0).round() as u32, u32::from(expected), "sampled at {layer}/{sample}/{x}/{y}");
                    if let Some((_, probe)) = &readback {
                        assert_eq!(probe.words()[i], u32::from(expected), "copied at {layer}/{sample}/{x}/{y}");
                    }
                }
            }
        }
    }
    if let Some((bits, probe)) = readback {
        drop(probe);
        unsafe { bindless::destroy_owned_image(&c.device, bits); }
        images.active.placer.release_on(c, bits);
    }
}

struct TestDepthStore(Arc<parking_lot::Mutex<NativeImages>>);

impl ImageStore for TestDepthStore {
    fn texture(&mut self, io: &mut Io<'_>, sharp: &[u32; 8], write: bool) -> Result<Surface, &'static str> {
        self.0.lock().texture(io, sharp, write)
    }
    fn color_target(&mut self, io: &mut Io<'_>, regs: &Regs, slot: u32) -> Result<Surface, &'static str> {
        self.0.lock().color_target(io, regs, slot)
    }
    fn depth_target(&mut self, io: &mut Io<'_>, regs: &Regs) -> Result<Surface, &'static str> {
        self.0.lock().depth_target(io, regs)
    }
    fn sampler(&mut self, sharp: &[u32; 4]) -> Result<vk::Sampler, &'static str> { self.0.lock().sampler(sharp) }
    fn written(&self, base: u64) -> Option<Surface> { self.0.lock().written(base) }
    fn attach_sparse(&mut self, host: Option<sparse::host::SharedBinder>, lane: Arc<sparse::feed::SparseLane>, pending: Arc<sparse::host::PendingMaps>) {
        self.0.lock().attach_sparse(host, lane, pending);
    }
    fn live_caller(&mut self, slot: usize) { self.0.lock().live_caller(slot); }
    fn set_live_life(&mut self, life: Arc<super::super::imagelife::ImageLife>) { self.0.lock().set_live_life(life); }
    fn set_live_flight(&mut self, flight: Arc<lockstat::Flight>) { self.0.lock().set_live_flight(flight); }
    fn preserve_sparse_depth(&mut self, io: &mut Io<'_>, change: &sparse::feed::ImageChange) -> bool {
        self.0.lock().preserve_sparse_depth(io, change)
    }
    fn abandon_sparse_depth(&mut self) { self.0.lock().abandon_sparse_depth(); }
    fn apply_sparse_depth(&mut self, io: &mut Io<'_>, changes: &[sparse::feed::ImageChange]) {
        self.0.lock().apply_sparse_depth(io, changes);
    }
    fn reap(&mut self, gate: &dyn RetireGate) { self.0.lock().reap(gate); }
}

#[test]
fn depthslice8_live_sparse_relocates_samples_and_keeps_guards() {
    use crate::gpu::native_frame::live::DepthTestLive;
    use crate::gpu::native_frame::msaa;
    use crate::hle::kernel::{memory::depth_test_mapping as mapping, ps5::PRT_APERTURES};
    use crate::mem::test_state;
    const FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
    let count = {
        let _device = test_state::DEVICE.lock();
        if let Err(why) = crate::gpu::vk::init() {
            eprintln!("depthslice8 live hardware skip: {why}");
            return;
        }
        let c = ctx();
        if !c.device_addresses || c.limits.standard_sample_locations == vk::FALSE {
            eprintln!("depthslice8 live hardware skip: BDA or standard sample locations unavailable");
            return;
        }
        let choose = |n| c.sparse_format_entries(FORMAT, vk::ImageType::TYPE_2D, vk::SampleCountFlags::from_raw(n),
            msaaimg::usage_ms(true, false, false), vk::ImageCreateFlags::empty());
        let mut count = None;
        for n in [4, 2, 8] {
            match choose(n) {
                Ok(_) => { count = Some(n); break; }
                Err(why) => eprintln!("depthslice8 live depth/stencil {n}x offer: {why}"),
            }
        }
        let Some(n) = count else {
            eprintln!("depthslice8 live hardware skip: no sparse multisampled depth/stencil format/count");
            return;
        };
        n
    };
    if !test_state::isolated(concat!(module_path!(), "::depthslice8_live_sparse_relocates_samples_and_keeps_guards")) { return }
    crate::mem::reserve_guest_range().unwrap();
    const W: u32 = 128;
    const H: u32 = 128;
    const SRC: u64 = crate::mem::MMAP_BASE + 0x1000_0000;
    const DST: u64 = SRC + 0x80_0000;
    const STENCIL: u64 = 0x20_0000;
    *PRT_APERTURES.lock() = [(SRC, 0xc0_0000), (0, 0), (0, 0)];
    let mut specs = Vec::new();
    for base in [SRC, DST] {
        let mut regs = target_regs(count.trailing_zeros(), 3, true, 24);
        set(&mut regs, 0x2801c, ((H - 1) << 16) | (W - 1));
        for (reg, addr) in [(0x28048, base), (0x28050, base), (0x2804c, base + STENCIL), (0x28054, base + STENCIL)] {
            set(&mut regs, reg, (addr >> 8) as u32);
        }
        let t = depth_target_spec(&regs).unwrap();
        let d = proof(&t, &regs);
        specs.push((t, d));
    }
    let stride = |plane| specs[0].1.plane(plane).unwrap().slice_stride();
    let planes = [(DsPlane::Depth, 0), (DsPlane::Stencil, STENCIL)];
    let mut outgoing = Vec::new();
    let mut old_dest = Vec::new();
    for (which, shift) in planes {
        let len = stride(which);
        for (base, records) in [(SRC, &mut outgoing), (DST, &mut old_dest)] {
            let p = mapping::alloc(len, 65536);
            mapping::map(base + shift, len, p);
            records.push((base + shift, len, p));
            let guard = mapping::alloc(len, 65536);
            mapping::map(base + shift + len, len, guard);
            records.push((base + shift + len, len, guard));
        }
    }
    let mut store = NativeImages::new();
    ImageStore::set_live_retire(&mut store);
    let pattern = msaa::depth_pattern(count, &msaa::Locations::Standard).unwrap();
    store.depth_bindings.depth_pattern = Some((pattern, false));
    let store = Arc::new(parking_lot::Mutex::new(store));
    let live = DepthTestLive::new(Box::new(TestDepthStore(store.clone())), true);
    depth_restore::prepare();
    let code = |plane, salt: u32, x: u32, y: u32, s: u32| {
        let id = salt + x * 5 + y * 11 + s * 31;
        if plane == DsPlane::Depth { ((id % 254 + 1) as f32 / 256.0).to_bits() } else { id & 255 }
    };
    live.with_io(|io| {
        let mut store = store.lock();
        for &(t, d) in &specs {
            store.create(io, plan(t, d)).unwrap();
            let e = &store.active.surfaces[&t.base];
            assert!(e.sparse.is_some(), "reported sparse shape fell back to {:?}", e.dense.as_ref().map(|d| d.fallback));
            assert!(!e.created_holes, "{:?}", e.pending);
        }
        for (base, layer, salt) in [(SRC, 0, 17), (DST, 1, 151)] {
            for (plane, _) in planes {
                let elem = if plane == DsPlane::Depth { 4 } else { 1 };
                let stride = W * H * elem;
                let mut bytes = Vec::new();
                for sample in 0..count {
                    for y in 0..H {
                        for x in 0..W {
                            bytes.extend_from_slice(&code(plane, salt, x, y, sample).to_le_bytes()[..elem as usize]);
                        }
                    }
                }
                let rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } };
                store.restore_samples_to_held(io, base, &bytes, &[depth_restore::Samples { plane, layer, rect, offset: 0, stride, mask: None }]).unwrap();
            }
            store.mark_written(base);
        }
    });
    let initial = live.finish();
    assert!(initial > 0);
    for records in [&outgoing, &old_dest] {
        for &(va, len, _) in records.iter().step_by(2) { mapping::unmap(va, len); }
    }
    live.new_submission();
    let unbound = live.finish();
    assert!(unbound > initial);
    for (source, target) in outgoing.iter().step_by(2).zip(old_dest.iter().step_by(2)) {
        mapping::map(target.0, source.1, source.2);
    }
    live.new_submission();
    assert!(live.finish() > unbound);
    let check = |relocated| {
        for (plane, _) in planes {
            let image = store.lock().active.surfaces[&DST].image;
            let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
            let aspect = if plane == DsPlane::Depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::STENCIL };
            let probe = Probe::of(image, FORMAT, aspect, (W, H), 2, count);
            live.with_io(|io| {
                io.rec.image_use(image, aspects, Use::Read);
                probe.record(io.rec.cmd(), count);
            });
            live.finish();
            for layer in 0..2 {
                for sample in 0..count {
                    for y in 0..H {
                        for x in 0..W {
                            let at = (((layer * count + sample) * H + y) * W + x) as usize;
                            let expected = if layer == 1 { code(plane, 151, x, y, sample) }
                                else if relocated { code(plane, 17, x, y, sample) } else { 0 };
                            assert_eq!(probe.words()[at], expected, "{plane:?} layer={layer} sample={sample} x={x} y={y}");
                        }
                    }
                }
            }
        }
    };
    check(true);
    live.reap();
    assert_eq!(store.lock().depth_bindings.depth_moves.retired_count(), 0);
    for (source, target) in outgoing.iter().step_by(2).zip(old_dest.iter().step_by(2)) {
        mapping::unmap(target.0, target.1);
        mapping::release(source.2, source.1);
        let fresh = mapping::alloc(target.1, 65536);
        mapping::map(target.0, target.1, fresh);
    }
    live.new_submission();
    check(false);
}

#[test]
fn depthslice8_live_dense_partial_unmap_and_replacement() {
    use crate::gpu::native_frame::{live::DepthTestLive, msaa};
    use crate::hle::kernel::{memory::depth_test_mapping as mapping, ps5::PRT_APERTURES};
    use crate::mem::test_state;
    const FORMAT: vk::Format = vk::Format::D32_SFLOAT_S8_UINT;
    let count = {
        let _device = test_state::DEVICE.lock();
        if let Err(why) = crate::gpu::vk::init() {
            eprintln!("depthslice8 dense hardware skip: {why}");
            return;
        }
        let c = ctx();
        if !c.device_addresses || c.limits.standard_sample_locations == vk::FALSE {
            eprintln!("depthslice8 dense hardware skip: BDA or standard sample locations unavailable");
            return;
        }
        let counts = msaaimg::sample_counts(FORMAT, msaaimg::usage_ms(true, false, false), vk::ImageCreateFlags::empty());
        let Some(n) = [4u32, 2, 8].into_iter().find(|n| counts.contains(vk::SampleCountFlags::from_raw(*n))) else {
            eprintln!("depthslice8 dense hardware skip: D32/S8 multisample attachment with copy and sampled usage unavailable");
            return;
        };
        n
    };
    if !test_state::isolated(concat!(module_path!(), "::depthslice8_live_dense_partial_unmap_and_replacement")) {
        eprintln!("depthslice8 dense device observation: {count}x, partial depth unmap and replacement, stale bytes and stencil controls");
        return;
    }
    crate::mem::reserve_guest_range().unwrap();
    const W: u32 = 65;
    const H: u32 = 67;
    const BASE: u64 = crate::mem::MMAP_BASE + 0x1000_0000;
    const STENCIL: u64 = BASE + 0x20_0000;
    const SOURCE: u64 = BASE + 0x40_0000;
    const SOURCE_STENCIL: u64 = SOURCE + 0x20_0000;
    *PRT_APERTURES.lock() = [(BASE, 0x30_0000), (SOURCE, 0x30_0000), (0, 0)];
    let mut regs = target_regs(count.trailing_zeros(), 3, true, 24);
    for (reg, addr) in [(0x28048, BASE), (0x28050, BASE), (0x2804c, STENCIL), (0x28054, STENCIL)] {
        set(&mut regs, reg, (addr >> 8) as u32);
    }
    let t = depth_target_spec(&regs).unwrap();
    let d = proof(&t, &regs);
    let ms = d.depth.raw_msaa_layout(DsPlane::Depth).unwrap().msaa.unwrap();
    let page = crate::mem::PAGE;
    let cut = mapping::alloc(page, 65536);
    mapping::map(BASE, page, cut);
    let z_after = ms.slice_size - page;
    mapping::map(BASE + page, z_after, mapping::alloc(z_after, 65536));
    mapping::map(BASE + ms.slice_size, ms.slice_size, mapping::alloc(ms.slice_size, 65536));
    let stencil = d.stencil.unwrap().range().len;
    mapping::map(STENCIL, stencil, mapping::alloc(stencil, 65536));
    depth_restore::prepare();
    let mut images = NativeImages::new();
    ImageStore::set_live_retire(&mut images);
    images.depth_bindings.depth_pattern = Some((msaa::depth_pattern(count, &msaa::Locations::Standard).unwrap(), false));
    let store = Arc::new(parking_lot::Mutex::new(images));
    let live = DepthTestLive::new(Box::new(TestDepthStore(store.clone())), false);
    live.with_io(|io| {
        let mut store = store.lock();
        store.create(io, plan(t, d)).unwrap();
        assert!(store.active.surfaces[&BASE].dense.is_some());
        assert!(!store.active.surfaces[&BASE].created_holes);
        let rect = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } };
        for (plane, elem) in [(DsPlane::Depth, 4), (DsPlane::Stencil, 1)] {
            let stride = ((W * H * elem) as u32).next_multiple_of(16);
            let mut bytes = vec![0; (stride * count) as usize];
            for sample in 0..count {
                let value = if plane == DsPlane::Depth { ((sample + 1) as f32 / 16.0).to_bits() } else { 0x5a + sample };
                let at = (stride * sample) as usize;
                for raw in bytes[at..at + (W * H * elem) as usize].chunks_exact_mut(elem as usize) {
                    raw.copy_from_slice(&value.to_le_bytes()[..elem as usize]);
                }
            }
            store.restore_samples_to_held(io, BASE, &bytes, &[depth_restore::Samples {
                plane, layer: 0, rect, offset: 0, stride, mask: None,
            }]).unwrap();
        }
        store.mark_written_levels(BASE, 0, 0, (0, 1));
    });
    live.finish();
    mapping::unmap(BASE, page);
    for replace in [false, true] {
        if replace {
            mapping::release(cut, page);
            mapping::map(BASE, page, mapping::alloc(page, 65536));
        }
        live.new_submission();
        live.with_io(|io| store.lock().apply_map_work(io).unwrap());
        let image = store.lock().active.surfaces[&BASE].image;
        let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let depth = Probe::of(image, FORMAT, vk::ImageAspectFlags::DEPTH, (W, H), 2, count);
        let st = Probe::of(image, FORMAT, vk::ImageAspectFlags::STENCIL, (W, H), 2, count);
        live.with_io(|io| {
            io.rec.image_use(image, aspects, Use::Read);
            depth.record(io.rec.cmd(), count);
            st.record(io.rec.cmd(), count);
        });
        live.finish();
        let mut became_missing = 0;
        let mut kept = 0;
        for sample in 0..count {
            for y in 0..H {
                for x in 0..W {
                    let at = ((sample * H + y) * W + x) as usize;
                    let missing = ms.offset(0, x, y, sample) < page;
                    let z = if missing {
                        became_missing += 1;
                        0
                    } else {
                        kept += 1;
                        ((sample + 1) as f32 / 16.0).to_bits()
                    };
                    assert_eq!(depth.words()[at], z, "x={x} y={y} sample={sample} replaced={replace}");
                    assert_eq!(st.words()[at], 0x5a + sample, "independent stencil sample");
                    let guard = at + (count * H * W) as usize;
                    assert_eq!((depth.words()[guard], st.words()[guard]), (0, 0), "untouched layer");
                }
            }
        }
        assert!(became_missing != 0 && kept != 0);
    }

    // Move a physical layer from the same logical slice of another image.
    // The backing contains zeros; only preservation of the Vulkan depth writes
    // can supply these nonzero values after changing guest VA.
    let moved = mapping::alloc(ms.slice_size, 65536);
    mapping::map(SOURCE, ms.slice_size, moved);
    mapping::map(SOURCE + ms.slice_size, ms.slice_size, mapping::alloc(ms.slice_size, 65536));
    mapping::map(SOURCE_STENCIL, stencil, mapping::alloc(stencil, 65536));
    for (reg, addr) in [(0x28048, SOURCE), (0x28050, SOURCE), (0x2804c, SOURCE_STENCIL), (0x28054, SOURCE_STENCIL)] {
        set(&mut regs, reg, (addr >> 8) as u32);
    }
    let from = depth_target_spec(&regs).unwrap();
    live.new_submission();
    live.with_io(|io| {
        let mut images = store.lock();
        images.create(io, plan(from, proof(&from, &regs))).unwrap();
        assert!(images.active.surfaces[&SOURCE].dense.is_some());
        let stride = (4 * W * H).next_multiple_of(16);
        let mut bytes = vec![0; (stride * count) as usize];
        for sample in 0..count {
            let at = (stride * sample) as usize;
            for texel in bytes[at..at + (4 * W * H) as usize].chunks_exact_mut(4) {
                texel.copy_from_slice(&((sample + 1) as f32 / 32.0).to_le_bytes());
            }
        }
        images.restore_samples_to_held(io, SOURCE, &bytes, &[depth_restore::Samples {
            plane: DsPlane::Depth, layer: 0,
            rect: vk::Rect2D::default().extent(vk::Extent2D { width: W, height: H }), offset: 0, stride, mask: None,
        }]).unwrap();
        images.mark_written_levels(SOURCE, 0, 0, (0, 1));
    });
    live.finish();
    mapping::unmap(SOURCE, ms.slice_size);
    mapping::unmap(BASE, ms.slice_size);
    live.new_submission();
    live.with_io(|io| store.lock().apply_map_work(io).unwrap());
    live.finish();
    mapping::map(BASE, ms.slice_size, moved);
    live.new_submission();
    let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    let image = store.lock().active.surfaces[&BASE].image;
    let depth = Probe::of(image, FORMAT, vk::ImageAspectFlags::DEPTH, (W, H), 2, count);
    let stencil = Probe::of(image, FORMAT, vk::ImageAspectFlags::STENCIL, (W, H), 2, count);
    live.with_io(|io| {
        store.lock().apply_map_work(io).unwrap();
        io.rec.image_use(image, aspects, Use::Read);
        depth.record(io.rec.cmd(), count);
        stencil.record(io.rec.cmd(), count);
    });
    live.finish();
    let pixels = (W * H) as usize;
    for sample in 0..count {
        let range = sample as usize * pixels..(sample + 1) as usize * pixels;
        let want = ((sample + 1) as f32 / 32.0).to_bits();
        assert!(depth.words()[range.clone()].iter().all(|&bits| bits == want), "moved sample {sample}");
        assert!(stencil.words()[range].iter().all(|&bits| bits == 0x5a + sample), "unmoved stencil sample {sample}");
    }
    assert!(depth.words()[pixels * count as usize..].iter().all(|&bits| bits == 0), "unmoved depth layer");
}
