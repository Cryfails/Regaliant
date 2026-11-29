//! The executor's draws (stage 3, docs/NATIVE-DESIGN.md 7a): graphics
//! pipelines of a native vertex (NGG) and pixel module, baked as the
//! translated renderer bakes its own (colour and depth formats, blending,
//! write masks, the topology's class, depth clamp) with the rest of the state
//! dynamic, set per draw from the title's registers (the caller's); draws
//! recorded inside dynamic rendering over the executor's images in GENERAL
//! layout, the index buffer and its records read from the mirror and the
//! record ring.

use super::{vkr, Exec};
use ash::vk;

/// What a graphics pipeline bakes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GfxDesc {
    pub colors: [vk::Format; 8],
    pub depth: vk::Format,
    /// CB_BLENDn_CONTROL of each target, and its write mask (RGBA bits).
    pub blend: [u32; 8],
    pub masks: [u8; 8],
    /// 0 points, 1 lines, 2 triangles.
    pub topology_class: u8,
    pub depth_clamp: bool,
    /// A rect list: each triangle's three corners make a rectangle (a
    /// geometry stage, `rdna::translate::gs::rect_list_gs`, as main's).
    pub rect: bool,
}

pub struct GfxPipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// The translations' and the driver's time to make it, and the translations' alone.
    pub made_in: std::time::Duration,
    pub translated_in: std::time::Duration,
    /// Its stores mark their dwords (`Pipe::marked`), and the marked modules' blocks when they
    /// were too big (`super::MARKED_BLOCKS_MAX`).
    pub marked: bool,
    pub heavy: usize,
}

/// A draw's dynamic state.
#[derive(Clone, Copy, Debug)]
pub struct DynState {
    pub viewport: vk::Viewport,
    pub scissor: vk::Rect2D,
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    pub topology: vk::PrimitiveTopology,
    pub restart: bool,
    pub z_test: bool,
    pub z_write: bool,
    pub z_op: vk::CompareOp,
    pub s_test: bool,
    /// Front and back: (fail, pass, depth fail, compare), reference, compare
    /// mask, write mask.
    pub stencil: [(vk::StencilOp, vk::StencilOp, vk::StencilOp, vk::CompareOp, u32, u32, u32); 2],
    /// Depth bias (constant, clamp, slope) when enabled.
    pub bias: Option<(f32, f32, f32)>,
    pub blend_constants: [f32; 4],
}

/// A draw's attachments: colour views by slot (with their format), the
/// depth view, and the render area.
pub struct Targets {
    pub colors: [Option<vk::ImageView>; 8],
    pub depth: Option<(vk::ImageView, bool)>,
    pub extent: (u32, u32),
    /// A DB_RENDER_CONTROL clear: the aspects, depth and stencil values,
    /// cleared over the draw's scissor (with no colour target, nothing else
    /// is drawn).
    pub ds_clear: Option<(vk::ImageAspectFlags, f32, u32)>,
}

#[derive(Clone, Copy, Debug)]
pub enum DrawArgs {
    Direct { count: u32, instances: u32, first_vertex: u32, first_instance: u32 },
    /// Indices at this guest address (in the mirror).
    Indexed { count: u32, instances: u32, index: u64, ty: vk::IndexType, base_vertex: i32, first_instance: u32 },
    /// Up to `max` records of `stride` bytes at `args` (the count at
    /// `count` when given), indexed from `index` when given; all in the mirror.
    Indirect { args: u64, max: u32, stride: u32, count: Option<u64>, index: Option<(u64, vk::IndexType)> },
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f & 0x1F {
        0 => B::ZERO,
        1 => B::ONE,
        2 => B::SRC_COLOR,
        3 => B::ONE_MINUS_SRC_COLOR,
        4 => B::SRC_ALPHA,
        5 => B::ONE_MINUS_SRC_ALPHA,
        6 => B::DST_ALPHA,
        7 => B::ONE_MINUS_DST_ALPHA,
        8 => B::DST_COLOR,
        9 => B::ONE_MINUS_DST_COLOR,
        10 => B::SRC_ALPHA_SATURATE,
        13 => B::CONSTANT_COLOR,
        14 => B::ONE_MINUS_CONSTANT_COLOR,
        15 => B::SRC1_COLOR,
        16 => B::ONE_MINUS_SRC1_COLOR,
        17 => B::SRC1_ALPHA,
        18 => B::ONE_MINUS_SRC1_ALPHA,
        19 => B::CONSTANT_ALPHA,
        20 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

fn blend_op(f: u32) -> vk::BlendOp {
    match f & 7 {
        0 => vk::BlendOp::ADD,
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    }
}

impl Exec {
    /// The graphics pipeline of a vertex and pixel stage with `d` baked.
    pub fn gfx_pipe(&self, vs: (&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec), ps: Option<(&[rdna::Inst], &rdna::analysis::Plan, &rdna::translate::Spec)>, d: &GfxDesc) -> Result<GfxPipe, String> {
        use rdna::translate::BindingKind as K;
        let t = std::time::Instant::now();
        let (mut vo, _) = rdna::translate::native::translate_native(vs.0, vs.1, vs.2)?;
        super::PIPE_PHASE.store(1, std::sync::atomic::Ordering::Relaxed);
        let mut po = match ps {
            Some(p) => Some(rdna::translate::native::translate_native(p.0, p.1, p.2)?.0),
            None => None,
        };
        // (Exact write-backs: marked modules past the limit made unmarked, `super::MARKED_BLOCKS_MAX`.)
        let is_marked = |o: &rdna::translate::Output| o.bindings.iter().any(|b| matches!(b.kind, K::Marks));
        let mut marked = is_marked(&vo) || po.as_ref().is_some_and(is_marked);
        let blocks = super::spv_blocks(&vo.spirv) + po.as_ref().map_or(0, |p| super::spv_blocks(&p.spirv));
        let mut heavy = 0;
        if marked && blocks > super::MARKED_BLOCKS_MAX {
            heavy = blocks;
            vo = rdna::translate::native::translate_native(vs.0, vs.1, &super::unmarked(vs.2))?.0;
            po = match ps {
                Some(p) => Some(rdna::translate::native::translate_native(p.0, p.1, &super::unmarked(p.2))?.0),
                None => None,
            };
            marked = false;
        }
        if let Ok(mut m) = super::PIPE_MODULES.lock() {
            *m = std::iter::once(vo.spirv.clone()).chain(po.as_ref().map(|p| p.spirv.clone())).collect();
        }
        super::PIPE_PHASE.store(2, std::sync::atomic::Ordering::Relaxed);
        let translated_in = t.elapsed();
        let mut bindings = vo.bindings.clone();
        if let Some(p) = &po {
            bindings.extend(p.bindings.iter().cloned());
        }
        let (set_layout, layout) = self.gpu.module_layout(&bindings)?;
        let destroy = |g: &crate::gpu::Gpu| unsafe {
            g.device.destroy_pipeline_layout(layout, None);
            g.device.destroy_descriptor_set_layout(set_layout, None);
        };
        let mut binds = Vec::new();
        for b in &bindings {
            match b.kind {
                K::SgprData => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.ring.buffer, super::RING_BYTES)),
                K::Gds => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.gds.buffer, self.gds.size)),
                K::Watchdog => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.watch.buffer, self.watch.size)),
                K::Debug => binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, self.debug.buffer, self.debug.size)),
                K::Marks if self.wmarks.is_some() => {
                    let m = self.wmarks.as_ref().unwrap();
                    binds.push((b.binding, vk::DescriptorType::STORAGE_BUFFER, m.buffer, m.size));
                }
                K::Address(_) => {}
                ref k => {
                    destroy(&self.gpu);
                    return Err(format!("binding {k:?}"));
                }
            }
        }
        let (pool, set) = match self.gpu.buffer_set(set_layout, &binds) {
            Ok(x) => x,
            Err(e) => {
                destroy(&self.gpu);
                return Err(e);
            }
        };
        let dev = &self.gpu.device;
        let module = |code: &[u32]| vkr(unsafe { dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None) }, "shader module");
        let vm = match module(&vo.spirv) {
            Ok(m) => m,
            Err(e) => {
                unsafe { dev.destroy_descriptor_pool(pool, None) };
                destroy(&self.gpu);
                return Err(e);
            }
        };
        let pm = match po.as_ref().map(|p| module(&p.spirv)).transpose() {
            Ok(m) => m,
            Err(e) => {
                unsafe {
                    dev.destroy_shader_module(vm, None);
                    dev.destroy_descriptor_pool(pool, None);
                }
                destroy(&self.gpu);
                return Err(e);
            }
        };
        let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main")];
        let gm = if d.rect {
            let mask = vo.param_mask | po.as_ref().map_or(0, |p| p.in_mask);
            match module(&rdna::translate::gs::rect_list_gs(vo.param_mask, mask)) {
                Ok(m) => Some(m),
                Err(e) => {
                    unsafe {
                        dev.destroy_shader_module(vm, None);
                        if let Some(m) = pm {
                            dev.destroy_shader_module(m, None);
                        }
                        dev.destroy_descriptor_pool(pool, None);
                    }
                    destroy(&self.gpu);
                    return Err(e);
                }
            }
        } else {
            None
        };
        if let Some(m) = gm {
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::GEOMETRY).module(m).name(c"main"));
        }
        if let Some(m) = pm {
            stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(m).name(c"main"));
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let topo = match d.topology_class {
            0 => vk::PrimitiveTopology::POINT_LIST,
            1 => vk::PrimitiveTopology::LINE_LIST,
            _ => vk::PrimitiveTopology::TRIANGLE_LIST,
        };
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topo);
        let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().depth_clamp_enable(d.depth_clamp).polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let dss = vk::PipelineDepthStencilStateCreateInfo::default();
        let n = d.colors.iter().rposition(|&f| f != vk::Format::UNDEFINED).map(|i| i + 1).unwrap_or(0);
        let formats: Vec<vk::Format> = d.colors[..n].to_vec();
        let atts: Vec<vk::PipelineColorBlendAttachmentState> = (0..n)
            .map(|i| {
                let b = d.blend[i];
                let enable = b & (1 << 30) != 0 && formats[i] != vk::Format::UNDEFINED;
                let sep = b & (1 << 29) != 0;
                let (cs, cf, cd) = (b & 0x1F, (b >> 5) & 7, (b >> 8) & 0x1F);
                let (asrc, af, ad) = if sep { ((b >> 16) & 0x1F, (b >> 21) & 7, (b >> 24) & 0x1F) } else { (cs, cf, cd) };
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(enable)
                    .src_color_blend_factor(blend_factor(cs))
                    .dst_color_blend_factor(blend_factor(cd))
                    .color_blend_op(blend_op(cf))
                    .src_alpha_blend_factor(blend_factor(asrc))
                    .dst_alpha_blend_factor(blend_factor(ad))
                    .alpha_blend_op(blend_op(af))
                    .color_write_mask(vk::ColorComponentFlags::from_raw(d.masks[i] as u32))
            })
            .collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&atts);
        let dyns = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::LINE_WIDTH,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
        ];
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
        let has_stencil = matches!(d.depth, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT);
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(d.depth).stencil_attachment_format(if has_stencil { d.depth } else { vk::Format::UNDEFINED });
        let info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vps)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&dss)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(layout)
            .push_next(&mut rendering)];
        let r = unsafe { dev.create_graphics_pipelines(self.gpu.pcache, &info, None) };
        self.gpu.pcache_dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        unsafe {
            dev.destroy_shader_module(vm, None);
            if let Some(m) = pm {
                dev.destroy_shader_module(m, None);
            }
            if let Some(m) = gm {
                dev.destroy_shader_module(m, None);
            }
        }
        match r {
            Ok(v) => Ok(GfxPipe { pipeline: v[0], layout, set_layout, pool, set, made_in: t.elapsed(), translated_in, marked, heavy }),
            Err((_, e)) => {
                unsafe { dev.destroy_descriptor_pool(pool, None) };
                destroy(&self.gpu);
                Err(format!("graphics pipeline: {e:?}"))
            }
        }
    }

    pub fn free_gfx_pipe(&self, p: GfxPipe) {
        unsafe {
            self.gpu.device.destroy_pipeline(p.pipeline, None);
            self.gpu.device.destroy_descriptor_pool(p.pool, None);
            self.gpu.device.destroy_pipeline_layout(p.layout, None);
            self.gpu.device.destroy_descriptor_set_layout(p.set_layout, None);
        }
    }

    /// An attachment view of one level and layer of `img`.
    pub fn attachment_view(&self, img: &super::NImage, format: vk::Format, level: u32, layer: u32) -> Result<vk::ImageView, String> {
        let depth = img.aspect.contains(vk::ImageAspectFlags::DEPTH);
        let aspect = if depth && matches!(img.desc.format, vk::Format::D32_SFLOAT_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D16_UNORM_S8_UINT) { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { img.aspect };
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: level, level_count: 1, base_array_layer: layer, layer_count: 1 };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT });
        let vt = if img.desc.ty3d { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let ci = vk::ImageViewCreateInfo::default().image(img.image).view_type(vt).format(format).subresource_range(range).push_next(&mut usage);
        vkr(unsafe { self.gpu.device.create_image_view(&ci, None) }, "attachment view")
    }

    /// Records a draw: both stages' records into the ring (placed), the
    /// attachments' rendering around it, its dynamic state.
    pub fn draw(&mut self, p: &GfxPipe, vs_rec: &[u32], ps_rec: Option<&[u32]>, t: &Targets, s: &DynState, args: DrawArgs) -> Result<(), String> {
        let at_v = self.ring_alloc(4 * vs_rec.len() as u64)?;
        unsafe { std::ptr::copy_nonoverlapping(vs_rec.as_ptr() as *const u8, self.ring.ptr.add(at_v as usize), 4 * vs_rec.len()) };
        let at_p = match ps_rec {
            Some(r) => {
                let a = self.ring_alloc(4 * r.len() as u64)?;
                unsafe { std::ptr::copy_nonoverlapping(r.as_ptr() as *const u8, self.ring.ptr.add(a as usize), 4 * r.len()) };
                a
            }
            None => 0,
        };
        if let DrawArgs::Indexed { index, .. } = args {
            if !self.mirror.contains(index, 4) {
                return Err(format!("indices at {index:#x} outside the mirror"));
            }
        }
        if let DrawArgs::Indirect { args: a, max, stride, count, index } = args {
            if !self.mirror.contains(a, max as u64 * stride as u64) || count.is_some_and(|c| !self.mirror.contains(c, 4)) || index.is_some_and(|(i, _)| !self.mirror.contains(i, 4)) {
                return Err(format!("indirect arguments at {a:#x} outside the mirror"));
            }
            self.mirror.claim(&self.gpu, a, max as u64 * stride as u64)?;
        }
        if let Some(a) = self.when {
            if self.mirror.contains(a & !3, 4) {
                self.mirror.claim(&self.gpu, a & !3, 4)?;
            }
        }
        // (An indirect draw's records through the guard pass, outside the rendering
        // instance: a record past 2^28 vertices (count times instances) is not the
        // console's draw, and such a shadow draw lost 4-2's device.)
        let guarded = match args {
            DrawArgs::Indirect { args: a, max, stride, index, .. } if max > 0 => Some(self.guard_args(a, max, stride, if index.is_some() { 5 } else { 4 }, 1 << 28, super::GUARD_DRAW)?),
            _ => None,
        };
        // (The open rendering instance continued unless the records' loads are copied first or
        // the draw is conditional: copies go outside it, and conditional rendering is begun
        // outside it and ended after it.)
        let copies = !self.rec_loads[0].is_empty() || (ps_rec.is_some() && !self.rec_loads[1].is_empty());
        let cb = self.cb_in(!copies && self.when.is_none())?;
        let copied = self.copy_rec_loads(cb, 0, at_v) | (ps_rec.is_some() && self.copy_rec_loads(cb, 1, at_p));
        self.rec_loads[1].clear();
        if copied {
            self.full_barrier(cb);
        }
        // (Begun outside the rendering instance, ended after it.)
        let begun = self.begin_when(cb)?;
        let d = &self.gpu.device;
        let colors: Vec<vk::RenderingAttachmentInfo> = t
            .colors
            .iter()
            .take(t.colors.iter().rposition(|c| c.is_some()).map(|i| i + 1).unwrap_or(0))
            .map(|c| match c {
                Some(v) => vk::RenderingAttachmentInfo::default().image_view(*v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE),
                None => vk::RenderingAttachmentInfo::default(),
            })
            .collect();
        let depth = t.depth.map(|(v, _)| vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE));
        let stencil = t.depth.filter(|(_, st)| *st).map(|(v, _)| vk::RenderingAttachmentInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::LOAD).store_op(vk::AttachmentStoreOp::STORE));
        let mut ri = vk::RenderingInfo::default().render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: t.extent.0, height: t.extent.1 } }).layer_count(1).color_attachments(&colors);
        if let Some(dd) = depth.as_ref() {
            ri = ri.depth_attachment(dd);
        }
        if let Some(ss) = stencil.as_ref() {
            ri = ri.stencil_attachment(ss);
        }
        let mut push_bytes = [0u8; 8];
        push_bytes[..4].copy_from_slice(&((at_v / 4) as u32).to_le_bytes());
        push_bytes[4..].copy_from_slice(&((at_p / 4) as u32).to_le_bytes());
        let clear_only = t.ds_clear.is_some() && t.colors.iter().all(|c| c.is_none());
        let mut key = super::PassKey { colors: [vk::ImageView::null(); 8], n: colors.len(), depth: t.depth.map_or(vk::ImageView::null(), |(v, _)| v), stencil: stencil.is_some(), extent: t.extent };
        for (k, c) in t.colors.iter().enumerate().take(8) {
            key.colors[k] = c.unwrap_or(vk::ImageView::null());
        }
        let reuse = !begun && self.open_pass == Some(key);
        if !reuse {
            self.end_pass(cb);
        }
        let d = &self.gpu.device;
        unsafe {
            if !reuse {
                d.cmd_begin_rendering(cb, &ri);
                self.stats.passes += 1;
            }
            // (Only what changed since this command buffer's last draw, `GfxCache`.)
            let c = &mut self.gfx_state;
            if c.serial != self.cb_serial {
                *c = super::GfxCache { serial: self.cb_serial, ..Default::default() };
            }
            if c.pipeline != p.pipeline {
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, p.pipeline);
                c.pipeline = p.pipeline;
            }
            let sets = (p.layout, p.set, self.gpu.heap_set);
            if c.sets != Some(sets) {
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, p.layout, 0, &[p.set, self.gpu.heap_set], &[]);
                c.sets = Some(sets);
            }
            d.cmd_push_constants(cb, p.layout, vk::ShaderStageFlags::ALL, 0, &push_bytes);
            let vp = s.viewport;
            let vpk = [vp.x.to_bits(), vp.y.to_bits(), vp.width.to_bits(), vp.height.to_bits(), vp.min_depth.to_bits(), vp.max_depth.to_bits()];
            if c.viewport != Some(vpk) {
                d.cmd_set_viewport(cb, 0, &[s.viewport]);
                c.viewport = Some(vpk);
            }
            let sc = (s.scissor.offset.x, s.scissor.offset.y, s.scissor.extent.width, s.scissor.extent.height);
            if c.scissor != Some(sc) {
                d.cmd_set_scissor(cb, 0, &[s.scissor]);
                c.scissor = Some(sc);
            }
            // (As main does it: the attachment cleared over the scissor.)
            if let Some((aspect, depth, stencil)) = t.ds_clear {
                let ca = vk::ClearAttachment { aspect_mask: aspect, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } } };
                d.cmd_clear_attachments(cb, &[ca], &[vk::ClearRect { rect: s.scissor, base_array_layer: 0, layer_count: 1 }]);
            }
            if self.stencil_probe && stencil.is_some() {
                let ca = vk::ClearAttachment { aspect_mask: vk::ImageAspectFlags::STENCIL, color_attachment: 0, clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0x5A } } };
                d.cmd_clear_attachments(cb, &[ca], &[vk::ClearRect { rect: vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 64, height: 64 } }, base_array_layer: 0, layer_count: 1 }]);
            }
            let c = &mut self.gfx_state;
            if !c.fixed {
                d.cmd_set_line_width(cb, 1.0);
                d.cmd_set_rasterizer_discard_enable(cb, false);
                d.cmd_set_depth_bounds_test_enable(cb, false);
                c.fixed = true;
            }
            let raster = (s.cull, s.front, s.topology, s.restart);
            if c.raster != Some(raster) {
                d.cmd_set_cull_mode(cb, s.cull);
                d.cmd_set_front_face(cb, s.front);
                d.cmd_set_primitive_topology(cb, s.topology);
                d.cmd_set_primitive_restart_enable(cb, s.restart);
                c.raster = Some(raster);
            }
            let depth = (s.z_test, s.z_write, s.z_op);
            if c.depth != Some(depth) {
                d.cmd_set_depth_test_enable(cb, s.z_test);
                d.cmd_set_depth_write_enable(cb, s.z_write);
                d.cmd_set_depth_compare_op(cb, s.z_op);
                c.depth = Some(depth);
            }
            let st = (s.s_test, s.stencil);
            if c.stencil != Some(st) {
                d.cmd_set_stencil_test_enable(cb, s.s_test);
                for (k, face) in [(0usize, vk::StencilFaceFlags::FRONT), (1, vk::StencilFaceFlags::BACK)] {
                    let o = s.stencil[k];
                    d.cmd_set_stencil_op(cb, face, o.0, o.1, o.2, o.3);
                    d.cmd_set_stencil_reference(cb, face, o.4);
                    d.cmd_set_stencil_compare_mask(cb, face, o.5);
                    d.cmd_set_stencil_write_mask(cb, face, o.6);
                }
                c.stencil = Some(st);
            }
            let bias = s.bias.map(|(k, cl, sl)| [k.to_bits(), cl.to_bits(), sl.to_bits()]);
            if c.bias != Some(bias) {
                d.cmd_set_depth_bias_enable(cb, s.bias.is_some());
                if let Some((k, cl, sl)) = s.bias {
                    d.cmd_set_depth_bias(cb, k, cl, sl);
                } else {
                    d.cmd_set_depth_bias(cb, 0.0, 0.0, 0.0);
                }
                c.bias = Some(bias);
            }
            let blend = s.blend_constants.map(f32::to_bits);
            if c.blend != Some(blend) {
                d.cmd_set_blend_constants(cb, &s.blend_constants);
                c.blend = Some(blend);
            }
            match args {
                _ if clear_only => {}
                DrawArgs::Direct { count, instances, first_vertex, first_instance } => d.cmd_draw(cb, count, instances.max(1), first_vertex, first_instance),
                DrawArgs::Indexed { count, instances, index, ty, base_vertex, first_instance } => {
                    d.cmd_bind_index_buffer(cb, self.mirror.buffer, index - self.mirror.base, ty);
                    d.cmd_draw_indexed(cb, count, instances.max(1), 0, base_vertex, first_instance);
                }
                DrawArgs::Indirect { args: a, max, stride, count, index } => {
                    let m = self.mirror.buffer;
                    let (rb, ro) = guarded.unwrap_or((m, a - self.mirror.base));
                    if let Some((i, ty)) = index {
                        d.cmd_bind_index_buffer(cb, m, i - self.mirror.base, ty);
                        match count {
                            Some(c) => d.cmd_draw_indexed_indirect_count(cb, rb, ro, m, c - self.mirror.base, max, stride),
                            None => d.cmd_draw_indexed_indirect(cb, rb, ro, max, stride),
                        }
                    } else {
                        match count {
                            Some(c) => d.cmd_draw_indirect_count(cb, rb, ro, m, c - self.mirror.base, max, stride),
                            None => d.cmd_draw_indirect(cb, rb, ro, max, stride),
                        }
                    }
                    self.stats.indirect += 1;
                }
            }
            if begun {
                d.cmd_end_rendering(cb);
            }
        }
        if !begun {
            self.open_pass = Some(key);
        }
        self.end_when(cb, begun);
        if self.serial {
            self.need_full();
        }
        self.stats.draws += 1;
        Ok(())
    }
}
