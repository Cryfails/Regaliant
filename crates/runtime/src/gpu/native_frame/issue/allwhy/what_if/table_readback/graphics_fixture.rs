//! Draw the real translated table lookup in both graphics stages, using
//! the same private slots and fenced batch read as diagnostic replay.

use super::{Arguments, At, Input, Lookup, Occurrence, Provenance, Run, Scope, Stage, TableLookupSite, TablePartition, ctx};
use crate::gpu::native_frame::{
    bindless::{self, TableLayout},
    compute::{CsGpu, VkGpu},
    draw::{DrawCall, DrawDevice, VkDraw, table_readback_fixture_calls},
    issue::{barrier::VkRecorder, seam::{BufRef, Recorder, Use}},
};
use crate::gpu::native_pass::direct::{
    part::{EmitState as State, EmitViewport as Viewport},
    shaders::Interface,
    store::{compute::{ComputeRegs, native_spec}, computevk::{create_replay_graphics_table_shader, table_probe_words_for_draw}},
    work::{DeviceWork, Site},
};
use ash::vk;
use crate::gpu::native_frame::hostlife::vk_lost;
use rdna::{analysis::ResKind, translate as tr};

pub(super) const EXPECTED_INPUTS: usize = 52;

struct StageFixture {
    module: vk::ShaderModule,
    object: vk::ShaderEXT,
    stage: Stage,
    seal: rdna::seal::TableProbeSeal,
    resource: usize,
    table: TableLayout,
    dwords: usize,
    sites: Vec<TableLookupSite>,
}

impl StageFixture {
    fn new(stage: Stage, set: vk::DescriptorSetLayout, draw_index: tr::TableProbeDrawIndex) -> Self {
        let op = rdna::tables::MIMG.iter().find(|(_, name)| name.split('/').next() == Some("image_load")).unwrap().0;
        // RDNA2 ISA SMEM and MIMG: load a T# by its byte offset and
        // issue an image_load through that table entry.
        let mut words = vec![
            0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
            (0x3c << 26) | (u32::from(op) << 18) | (0xf << 8) | (1 << 3),
            (4 << 8) | (2 << 16),
            0xbf8c_c07f,
            (0x3c << 26) | (u32::from(op) << 18) | (0xf << 8) | (1 << 3),
            (4 << 8) | (2 << 16),
        ];
        if stage == Stage::Vertex {
            // v_mov_b32 v0..v2, 0; v_mov_b32 v3, 1.0; exp pos0 done.
            // The point covers the middle of the fixture's one-pixel viewport.
            words.extend([0x7e00_0280, 0x7e02_0280, 0x7e04_0280, 0x7e06_02f2, 0xf800_08cf, 0x0302_0100]);
        }
        words.push(0xbf81_0000);
        let code = rdna::decode_native_program(&words).unwrap();
        let regs = ComputeRegs { rsrc1: 0, rsrc2: (4 << 1) | (1 << 7), num_thread: [1; 3] };
        let plan = rdna::analysis::analyze_native(&code, 4, 0, &Default::default());
        let resource = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let resources = plan.resources.iter().map(|res| match res.kind {
            ResKind::Global => tr::ResSpec::Global,
            ResKind::ImageTable => tr::ResSpec::Image { dim: tr::ImageDim::D2, class: tr::NumClass::Float, depth: false },
            kind => panic!("unexpected graphics table resource {kind:?}"),
        }).collect();
        let mut spec = native_spec(&regs, false, resources);
        spec.stage = stage;
        spec.bindless = true;
        spec.addresses = true;
        spec.sgpr_pc = Some(tr::sgpr_pc_offset(stage));
        spec.clip_planes = stage == Stage::Vertex;

        let canonical = crate::gpu::offer_modes::translate_stage(&code, &plan, &spec).unwrap().spirv;
        let (diagnostic, seal, sites) = table_probe_words_for_draw(&code, &spec, draw_index).unwrap();
        // The ordinary live and strict entry still emits exactly the same
        // words with the same offer after the WhatIf variant was built.
        let off = crate::gpu::offer_modes::translate_stage(&code, &plan, &spec).unwrap().spirv;
        assert_eq!(off, canonical);
        assert_ne!(diagnostic, crate::gpu::spirv_code::module_code_for_objects(&off).as_ref());
        assert_eq!(sites.len(), 2);
        assert_ne!(sites[0].image_pc, sites[1].image_pc);
        assert!(sites.iter().all(|site| site.resource == resource));
        let (module, object) = if ctx().direct.is_some() {
            let layout = [set];
            let interface = Interface { set_layouts: &layout, push_ranges: &bindless::PUSH_RANGE, layout_generation: 0 };
            let shader = create_replay_graphics_table_shader(&interface, true, &code, &spec, draw_index).unwrap();
            assert_eq!(shader.sites.as_ref(), sites);
            (vk::ShaderModule::null(), shader.shader)
        } else {
            let module = unsafe {
                ctx().device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&diagnostic), None, Site::Exec)
            }.unwrap();
            (module, vk::ShaderEXT::null())
        };
        let table = TableLayout::of(&plan, &[], resource);
        let dwords = if spec.clip_planes {
            tr::clip_info_offset(&plan, true) + 1
        } else {
            tr::sgpr_data_dwords_bindless(&plan)
        } as usize;
        Self { module, object, stage, seal, resource, table, dwords, sites }
    }

    /// The unobserved-selection row's inputs: the same markers under the ordered writer log's answer for the stage's reads.
    fn expected_ordered(&self, inputs: &mut Vec<Input>, at: At, epoch: u64, slot: Option<u32>, provenance: &Provenance) {
        let (scenario, specialization) = if self.stage == Stage::Vertex { ("ordered_graphics_vertex", "vertex") } else { ("ordered_graphics_pixel", "pixel") };
        let classes: &[&'static str] = match slot {
            Some(0) => &["inside", "null"],
            Some(_) => &["inside", "bound"],
            None => &["outside"],
        };
        for _site in &self.sites {
            for &class in classes {
                inputs.push(Input {
                    row: super::UNOBSERVED_SELECTION, scenario, class,
                    occurrence: Occurrence { command: at.cmd(), version: epoch, generation: 0 },
                    run: Run::Fixture, provenance: provenance.clone(), device_offer: 1, specialization,
                });
            }
        }
    }

    fn expected(&self, inputs: &mut Vec<Input>, at: At, epoch: u64, entries: u32, index: u32, slot: Option<u32>) {
        use super::super::wifrange::replay_row;
        let (scenario, specialization) = if self.stage == Stage::Vertex { ("graphics-vertex", "vertex") } else { ("graphics-pixel", "pixel") };
        let owner = "issue/allwhy/what_if.rs::Scope::fence";
        for site in &self.sites {
            let mut add = |check, class, partition| inputs.push(Input {
                row: replay_row(owner, check), scenario, class,
                occurrence: Occurrence { command: at.cmd(), version: epoch, generation: 0 },
                run: Run::Fixture,
                provenance: Provenance::TableLookup { launch: 0, resource: self.resource, image_pc: site.image_pc, load_pc: site.load_pc,
                    index, entries, slot, partition },
                device_offer: 1, specialization,
            });
            add("table.select.index_rejected", if slot.is_some() { "inside" } else { "outside" }, None);
            if let Some(slot) = slot {
                add("table.select.null_selected", if slot != 0 { "bound" } else { "null" }, Some(TablePartition::SelectedSlot));
            }
        }
    }
}

pub(super) struct Fixture {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    objects: [vk::ShaderEXT; 2],
    args: (vk::Buffer, vk::DeviceMemory),
}

impl Drop for Fixture {
    fn drop(&mut self) {
        unsafe {
            ctx().device.destroy_pipeline(self.pipeline, None);
            ctx().device.destroy_pipeline_layout(self.layout, None);
            if let Some(direct) = &ctx().direct {
                for object in self.objects {
                    direct.shaders.destroy_shader(object, None);
                }
            }
            ctx().device.destroy_buffer(self.args.0, None);
            ctx().device.free_memory(self.args.1, None);
        }
    }
}

fn setup(stages: &[StageFixture; 2], set: vk::DescriptorSetLayout, area: vk::Rect2D) -> Fixture {
    let c = ctx();
    let layout = unsafe {
        c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&[set]).push_constant_ranges(&bindless::PUSH_RANGE), None).map_err(vk_lost("vkCreatePipelineLayout"))
    }.unwrap();
    let args = c.device_buffer(128, vk::BufferUsageFlags::INDIRECT_BUFFER | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).unwrap();
    let objects = [stages[0].object, stages[1].object];
    if c.direct.is_some() {
        return Fixture { pipeline: vk::Pipeline::null(), layout, objects, args };
    }
    let shaders = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(stages[0].module).name(c"main"),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(stages[1].module).name(c"main"),
    ];
    let vertex = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::POINT_LIST);
    let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }];
    let scissors = [area];
    let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL).line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let blend = vk::PipelineColorBlendStateCreateInfo::default();
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&shaders).vertex_input_state(&vertex).input_assembly_state(&assembly).viewport_state(&viewport)
        .rasterization_state(&raster).multisample_state(&samples).color_blend_state(&blend).layout(layout)
        .push_next(&mut rendering);
    // Keep the seal fixtures runnable on devices without shader objects.
    let pipeline = unsafe {
        c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec)
    }.unwrap()[0];
    for stage in stages {
        unsafe { c.device.destroy_shader_module(stage.module, None) };
    }
    Fixture { pipeline, layout, objects, args }
}

pub(super) fn record(
    scope: &mut Scope, inputs: &mut Vec<Input>, gpu: &mut VkGpu, rec: &mut VkRecorder,
    set_layout: vk::DescriptorSetLayout, bound_slot: u32,
) -> Vec<Fixture> {
    let mut fixtures = vec![record_with_index(scope, inputs, gpu, rec, set_layout, bound_slot, tr::TableProbeDrawIndex::Single)];
    if multi_record_offer() {
        fixtures.push(record_with_index(scope, inputs, gpu, rec, set_layout, bound_slot, tr::TableProbeDrawIndex::Varying(0)));
    }
    fixtures
}

pub(super) fn multi_record_offer() -> bool {
    let offer = crate::gpu::offer::shader_current().unwrap();
    offer.report.features.shader_draw_parameters && offer.report.features.multi_draw_indirect
        && ctx().limits.max_draw_indirect_count >= 3
}

fn record_with_index(
    scope: &mut Scope, inputs: &mut Vec<Input>, gpu: &mut VkGpu, rec: &mut VkRecorder,
    set_layout: vk::DescriptorSetLayout, bound_slot: u32, draw_index: tr::TableProbeDrawIndex,
) -> Fixture {
    let device = &ctx().device;
    let stages = [StageFixture::new(Stage::Vertex, set_layout, draw_index), StageFixture::new(Stage::Fragment, set_layout, draw_index)];
    let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1, height: 1 });
    let fixture = setup(&stages, set_layout, area);
    let mut draw_device = ctx().direct.as_ref().map(|_| VkDraw::new().unwrap());
    let set = bindless::table().unwrap().set;
    let range = BufRef { buffer: fixture.args.0, offset: 0, len: 128 };
    let mut args = [0; 32];
    // Offset 0 is a zero count; offset 4 selects two draws from the
    // three records at offset 16. The final record has no instances.
    args[1] = 2;
    args[4..16].copy_from_slice(&[1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0]);
    if draw_index == tr::TableProbeDrawIndex::Single {
        // Two VkDrawIndexedIndirectCommand records, used one per call on
        // the fixture's made-up device. The index at offset 112 is zero.
        args[12..22].copy_from_slice(&[1, 1, 0, 0, 0, 1, 1, 0, 0, 0]);
    } else {
        args[16..31].copy_from_slice(&[1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0]);
    }
    rec.cp_write(range, &args).unwrap();
    rec.buffer_use(range, Use::Indirect);
    rec.buffer_use(BufRef { offset: 124, len: 4, ..range }, Use::Read);
    // The stage's descriptor words were written by one executed command: the writer log held at every draw's read.
    let reads = vec![(crate::mem::GUEST_BASE, 16)];
    let (view, ordered) = super::super::wifdraw::indirect::with_fixture_view_held(|view, reader| {
        let provenance = super::super::wifdraw::stage_t::expected_input(view, reader, super::UNOBSERVED_SELECTION, "vertex", &reads).provenance;
        (view.clone(), provenance)
    });
    let fixed = tr::IMAGE_TABLE_LEN;
    let limit = tr::IMAGE_TABLE_MAX;
    let cases = [
        (1, 0, true), (1, 0, false), (1, 1, false),
        (fixed, fixed - 1, true), (fixed + 1, fixed, false),
        (limit, limit - 1, true), (limit, limit, false), (0, u32::MAX >> 5, false),
    ];
    let calls = if draw_index == tr::TableProbeDrawIndex::Single {
        let mut calls: Vec<_> = (0..12).map(|draw| {
            let call = if draw == 10 {
                DrawCall::Indirect { indexed: false, buffer: fixture.args.0, offset: 16,
                    count: u32::from(ctx().draw_indirect_count), stride: 16, count_offset: ctx().draw_indirect_count.then_some(0) }
            } else {
                DrawCall::Direct { indexed: false, vertices: 1, instances: 1, first: 0, offset: 0 }
            };
            (draw, 100 + draw as u64, 0, call, false)
        }).collect();
        for (indexed, seq) in [(false, 112), (true, 113)] {
            for (launch, call) in table_readback_fixture_calls(indexed, fixture.args.0).into_iter().enumerate() {
                calls.push((0, seq, launch as u64, call, launch == 1));
            }
        }
        for (indexed, seq) in [(true, 116), (false, 117)] {
            calls.push((0, seq, 0, DrawCall::Direct { indexed, vertices: 1, instances: 1, first: 1, offset: 0 }, true));
        }
        calls
    } else {
        let counted = ctx().draw_indirect_count;
        let mut calls: Vec<_> = [(114, counted.then_some(4)), (115, None)].into_iter().map(|(seq, count_offset)| {
            (0, seq, 0, DrawCall::Indirect { indexed: false, buffer: fixture.args.0, offset: 16,
                count: 3, stride: 16, count_offset }, false)
        }).collect();
        for (seq, indexed, has_count) in [(118, false, false), (119, false, true), (120, true, false), (121, true, true)] {
            if has_count && !counted { continue; }
            calls.push((0, seq, 0, DrawCall::Indirect { indexed, buffer: fixture.args.0,
                offset: if indexed { 64 } else { 16 }, count: 3, stride: if indexed { 20 } else { 16 },
                count_offset: has_count.then_some(4) }, true));
        }
        calls
    };
    for (draw, seq, launch, call, silent) in calls {
        let at = At { queue: 0, submit: 1, seq, packet: 0 };
        let epoch = rec.write_epoch();
        let cb = rec.cmd();
        let arguments = call.arguments();
        let tickets = std::array::from_fn::<_, 2, _>(|i| {
            let stage = &stages[i];
            // Different selections in the two active stages prove they
            // cannot count each other's branch for the same draw.
            let (entries, index, bound) = cases[(draw + 3 * i) % cases.len()];
            let mut block = vec![0; stage.dwords];
            block[2] = index << 5;
            let extent = stage.table.reserve(&mut block, entries as usize);
            let selected = (index < entries).then_some(if bound { bound_slot } else { 0 });
            if let Some(slot) = selected {
                block[stage.table.entries(extent).at(index as usize)] = slot;
            }
            if seq < 100 + cases.len() as u64 {
                stage.expected(inputs, at, epoch, entries, index, selected);
                stage.expected_ordered(inputs, at, epoch, selected, &ordered);
            }
            let (buffer, offset) = gpu.upload_resolved(cb, &block).unwrap();
            let address = gpu.address_of(buffer).unwrap() + offset;
            let mut ticket = scope.shader_probe.begin_graphics(
                at, launch, cb, stage.stage, address, epoch,
                &[Lookup { table: stage.resource, entries: entries as usize }], arguments, &stage.sites, stage.seal,
            ).unwrap();
            ticket.hold_stage_reads(view.clone(), reads.clone());
            ticket
        });
        if seq == 108 || seq == 109 {
            scope.shader_probe.test_limit_sites(cb, &tickets[0], (draw - 8) as u32);
        }
        if silent {
            for ticket in &tickets {
                scope.shader_probe.test_limit_sites(cb, ticket, 0);
            }
        }
        let mut push = [0u8; bindless::PUSH_BYTES as usize];
        // Null and rejected lookups still write the ordinary refusal ring.
        push[8..12].copy_from_slice(&(at.seq as u32).to_le_bytes());
        push[16..24].copy_from_slice(&rec.ring().address().to_le_bytes());
        push[24..32].copy_from_slice(&tickets[0].graphics_address().to_le_bytes());
        push[32..40].copy_from_slice(&tickets[1].graphics_address().to_le_bytes());
        if let Some(draw) = &mut draw_device {
            let state = State {
                viewport: Viewport::from(vk::Viewport { x: 0.0, y: 0.0, width: 1.0, height: 1.0, min_depth: 0.0, max_depth: 1.0 }),
                scissor: area, topology: vk::PrimitiveTopology::POINT_LIST, depth_clip: true,
                cull: if seq == 112 && launch == 0 { vk::CullModeFlags::BACK }
                    else if seq == 112 { vk::CullModeFlags::FRONT } else { vk::CullModeFlags::NONE },
                line_width: 1.0f32.to_bits(), samples: vk::SampleCountFlags::TYPE_1, sample_mask: [1, 0],
                ..Default::default()
            };
            draw.set_state(cb, None, &state);
            draw.bind_shaders(cb, fixture.objects[0], Some(fixture.objects[1]), vk::ShaderEXT::null());
            draw.bind_bindless_set(cb, fixture.layout);
            draw.push_bindless_constants(cb, fixture.layout, [0; 2], at.seq as u32, at.queue, rec.ring().address(), 0,
                [tickets[0].graphics_address(), tickets[1].graphics_address()]);
        } else {
            unsafe {
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, fixture.pipeline);
                device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, fixture.layout, 0, &[set], &[]);
                device.cmd_push_constants(cb, fixture.layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
            }
        }
        unsafe {
            device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1));
            if matches!(call, DrawCall::Direct { indexed: true, .. } | DrawCall::Indirect { indexed: true, .. }) {
                device.cmd_bind_index_buffer(cb, fixture.args.0, 124, vk::IndexType::UINT16);
            }
            if let Some(draw) = &mut draw_device {
                call.record(draw, cb);
            } else {
                match call {
                    DrawCall::Direct { indexed: true, vertices, instances, first, offset } => device.cmd_draw_indexed(cb, vertices, instances, 0, offset, first),
                    DrawCall::Direct { vertices, instances, first, offset, .. } => device.cmd_draw(cb, vertices, instances, offset as u32, first),
                    DrawCall::Indirect { buffer, offset, count, stride, indexed: true, count_offset: Some(at), .. } =>
                        device.cmd_draw_indexed_indirect_count(cb, buffer, offset, buffer, at, count, stride),
                    DrawCall::Indirect { buffer, offset, count, stride, indexed: true, count_offset: None } =>
                        device.cmd_draw_indexed_indirect(cb, buffer, offset, count, stride),
                    DrawCall::Indirect { buffer, offset, count, stride, count_offset: Some(at), .. } =>
                        device.cmd_draw_indirect_count(cb, buffer, offset, buffer, at, count, stride),
                    DrawCall::Indirect { buffer, offset, count, stride, .. } =>
                        device.cmd_draw_indirect(cb, buffer, offset, count, stride),
                    DrawCall::Mesh { .. } => unreachable!("the fixture's draws are vertex draws"),
                }
            }
            device.cmd_end_rendering(cb);
        }
        for (i, ticket) in tickets.into_iter().enumerate() {
            if seq != 111 || i == 0 {
                scope.shader_probe.queue(ticket);
            }
        }
    }
    fixture
}
