//! Draw the real translated table lookup in both graphics stages, using
//! the same private slots and fenced batch read as diagnostic replay.

use super::{At, Input, Lookup, Occurrence, Provenance, Run, Scope, Stage, TablePartition, ctx};
use crate::gpu::native_frame::{
    bindless::{self, TableLayout},
    compute::{CsGpu, VkGpu},
    issue::{barrier::VkRecorder, seam::Recorder},
};
use crate::gpu::native_pass::direct::{
    store::{compute::{ComputeRegs, native_spec}, computevk::table_probe_words},
    work::{DeviceWork, Site},
};
use ash::vk;
use rdna::{analysis::ResKind, translate as tr};

pub(super) const EXPECTED_INPUTS: usize = 26;

struct StageFixture {
    module: vk::ShaderModule,
    stage: Stage,
    seal: rdna::seal::TableProbeSeal,
    resource: usize,
    table: TableLayout,
    dwords: usize,
}

impl StageFixture {
    fn new(stage: Stage) -> Self {
        let op = rdna::tables::MIMG.iter().find(|(_, name)| name.split('/').next() == Some("image_load")).unwrap().0;
        // RDNA2 ISA SMEM and MIMG: load a T# by its byte offset and
        // issue an image_load through that table entry.
        let mut words = vec![
            0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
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
        let (diagnostic, seal) = table_probe_words(&code, &spec).unwrap();
        // The ordinary live and strict entry still emits exactly the same
        // words with the same offer after the WhatIf variant was built.
        let off = crate::gpu::offer_modes::translate_stage(&code, &plan, &spec).unwrap().spirv;
        assert_eq!(off, canonical);
        assert_ne!(diagnostic, crate::gpu::spirv_code::module_code_for_objects(&off).as_ref());
        let module = unsafe {
            ctx().device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&diagnostic), None, Site::Exec)
        }.unwrap();
        let table = TableLayout::of(&plan, &[], resource);
        let dwords = if spec.clip_planes {
            tr::clip_info_offset(&plan, true) + 1
        } else {
            tr::sgpr_data_dwords_bindless(&plan)
        } as usize;
        Self { module, stage, seal, resource, table, dwords }
    }

    fn expected(&self, inputs: &mut Vec<Input>, at: At, epoch: u64, entries: u32, index: u32, slot: Option<u32>) {
        use super::super::wifrange::replay_row;
        let (scenario, specialization) = if self.stage == Stage::Vertex { ("graphics-vertex", "vertex") } else { ("graphics-pixel", "pixel") };
        let owner = "issue/allwhy/what_if.rs::Scope::fence";
        let mut add = |check, class, partition| inputs.push(Input {
            row: replay_row(owner, check), scenario, class,
            occurrence: Occurrence { command: at.cmd(), version: epoch, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::TableLookup { resource: self.resource, index, entries, slot, partition },
            device_offer: 1, specialization,
        });
        add("table.select.index_rejected", if slot.is_some() { "inside" } else { "outside" }, None);
        if let Some(slot) = slot {
            add("table.select.null_selected", if slot != 0 { "bound" } else { "null" }, Some(TablePartition::SelectedSlot));
        }
    }
}

pub(super) struct Pipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        unsafe {
            ctx().device.destroy_pipeline(self.pipeline, None);
            ctx().device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn pipeline(stages: &[StageFixture; 2], set: vk::DescriptorSetLayout, area: vk::Rect2D) -> Pipeline {
    let c = ctx();
    let layout = unsafe {
        c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&[set]).push_constant_ranges(&bindless::PUSH_RANGE), None)
    }.unwrap();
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
    // Use a graphics pipeline in the fixture so only the replay shader
    // object itself requires VK_EXT_shader_object.
    let pipeline = unsafe {
        c.device.work_graphics_pipelines(vk::PipelineCache::null(), &[info], None, Site::Exec)
    }.unwrap()[0];
    for stage in stages {
        unsafe { c.device.destroy_shader_module(stage.module, None) };
    }
    Pipeline { pipeline, layout }
}

pub(super) fn record(
    scope: &mut Scope, inputs: &mut Vec<Input>, gpu: &mut VkGpu, rec: &mut VkRecorder,
    set_layout: vk::DescriptorSetLayout, bound_slot: u32,
) -> Pipeline {
    let device = &ctx().device;
    let stages = [StageFixture::new(Stage::Vertex), StageFixture::new(Stage::Fragment)];
    let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1, height: 1 });
    let pipeline = pipeline(&stages, set_layout, area);
    let set = bindless::table().unwrap().set;
    let fixed = tr::IMAGE_TABLE_LEN;
    let limit = tr::IMAGE_TABLE_MAX;
    let cases = [
        (1, 0, true), (1, 0, false), (1, 1, false),
        (fixed, fixed - 1, true), (fixed + 1, fixed, false),
        (limit, limit - 1, true), (limit, limit, false), (0, u32::MAX >> 5, false),
    ];
    for draw in 0..cases.len() {
        let at = At { queue: 0, submit: 1, seq: 100 + draw as u64, packet: 0 };
        let epoch = rec.write_epoch();
        let cb = rec.cmd();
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
            stage.expected(inputs, at, epoch, entries, index, selected);
            let (buffer, offset) = gpu.upload_resolved(cb, &block).unwrap();
            let address = gpu.address_of(buffer).unwrap() + offset;
            scope.shader_probe.begin_graphics(
                at, cb, stage.stage, address, epoch,
                &[Lookup { table: stage.resource, entries: entries as usize }], stage.seal,
            ).unwrap()
        });
        let mut push = [0u8; bindless::PUSH_BYTES as usize];
        // Null and rejected lookups still write the ordinary refusal ring.
        push[8..12].copy_from_slice(&(at.seq as u32).to_le_bytes());
        push[16..24].copy_from_slice(&rec.ring().address().to_le_bytes());
        push[24..32].copy_from_slice(&tickets[0].graphics_address().to_le_bytes());
        push[32..40].copy_from_slice(&tickets[1].graphics_address().to_le_bytes());
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline.pipeline);
            device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, pipeline.layout, 0, &[set], &[]);
            device.cmd_push_constants(cb, pipeline.layout, bindless::PUSH_RANGE[0].stage_flags, 0, &push);
            device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1));
            device.cmd_draw(cb, 1, 1, 0, 0);
            device.cmd_end_rendering(cb);
        }
        for ticket in tickets {
            scope.shader_probe.queue(ticket);
        }
    }
    pipeline
}
