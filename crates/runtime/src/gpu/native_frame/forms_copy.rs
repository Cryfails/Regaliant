//! The copy form of a draw (covdbs4, `DB_RENDER_CONTROL.DEPTH_COPY` and `STENCIL_COPY`): the draw's own geometry with the plane-fetch pixel stage.
//!
//! The PS5's copy draw writes the bound depth or stencil plane's value at each pixel and sample its geometry covers into the bound colour surface (radeonsi
//! `si_blit_dbcb_copy`, quoted in `targets/depth_block.rs`). The PC way: the game's pixel stage is replaced by `rdna::kernels::plane_copy` (an `OpImageFetch` of
//! the plane at the fragment's pixel and covered sample, exported to Location 0), the vertex stage stays the game's (and, for a rect list, covvgt2a's geometry
//! stage that adds the fourth corner), and the plane is bound as set 1 beside the program's own set 0.
//!
//! Shader objects: every stage bound together must have been created with identically defined set layouts and push ranges (Vulkan, vkCmdDraw
//! VUID-vkCmdDraw-None-08878 and 08879), so the form makes ALL its stage objects against one extended interface, the program's set layouts followed by the
//! plane set's, with the program's own push ranges. The program's pipeline layout and the extended one are compatible for the program's sets and for the push
//! constants (Vulkan, Pipeline Layouts, Pipeline Layout Compatibility), so the draw binds set 0 and pushes its constants as it always does and then binds set 1
//! with the extended layout. Every program layout has exactly its own set (a plain program) or the bindless table (a bindless one), so the plane set is set 1.
//!
//! Cost, once per key on the form worker: the stage objects again (a vertex, a geometry for a rect, a fragment), one pipeline layout (milliseconds); counted
//! in the session's `forms::BUDGET`. Per copy draw (CPU): one hash lookup, one view-cache lookup, one descriptor set from the frame's pool with one write and
//! one bind. GPU: one texel fetch and one colour write per covered pixel and sample.

use super::forms::{refusal, CopyParams, FormSource, RectParams};
use super::issue::seam::{CopyBind, GraphicsProgram};
use ash::vk;
use parking_lot::Mutex;
use rdna::kernels::plane_copy::{CopyKernel, Plane};
use std::sync::Arc;
use std::time::Instant;

/// The plane set's layout the copy forms are made against: one sampled image, binding 0, fragment stage (an ordinary set layout, not a push one: the draw's set
/// pool allocates it). One per form service (`forms::Shared`), made on the form worker at the first copy form and destroyed with the service, after the pipeline
/// layouts that refer to it: no process-wide state, so a second device in one process gets its own.
#[derive(Default)]
pub struct PlaneSet {
    layout: Mutex<Option<vk::DescriptorSetLayout>>,
}

impl PlaneSet {
    pub(crate) fn layout(&self) -> Result<vk::DescriptorSetLayout, &'static str> {
        let mut held = self.layout.lock();
        if let Some(l) = *held {
            return Ok(l);
        }
        let c = crate::gpu::vk::ctx();
        let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(1).stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let l = unsafe { c.device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None) }.map_err(super::hostlife::vk_lost("vkCreateDescriptorSetLayout")).map_err(|_| refusal::CREATE)?;
        *held = Some(l);
        Ok(l)
    }

    /// Destroys the layout if one was made (the service's teardown, after every copy form's pipeline layout).
    pub(crate) fn destroy(&self) {
        if let Some(l) = self.layout.lock().take() {
            if let Some(c) = crate::gpu::vk::try_ctx() {
                unsafe { c.device.destroy_descriptor_set_layout(l, None) };
            }
        }
    }
}

/// The kernel a copy draw needs: the plane, whether the plane is multisampled, whether the rendering is layered, and the device's float exactness.
pub fn kernel_of(depth: bool, samples: u32, layered: bool, float32_exact: bool) -> CopyKernel {
    CopyKernel { plane: if depth { Plane::Depth } else { Plane::Stencil }, ms: samples > 1, arrayed: layered, float32_exact }
}

/// The colour outputs of a copy form: one output at Location 0, a float for the depth, an unsigned integer for the stencil.
pub fn copy_map(plane: Plane) -> super::forms::MrtMap {
    let mut classes = [0u8; 8];
    classes[0] = if plane == Plane::Depth { 1 } else { 1 << 2 };
    let mut at = [u32::MAX; 8];
    at[0] = 0;
    super::forms::MrtMap { split: 0, classes, at, count: 1, dual: false }
}

/// The program a copy draw is drawn with, from the stored program `base` with its stage objects replaced (`objects`: vertex, geometry if a rect, fragment) and
/// the extended layouts. Pure, so that a test builds it without a device.
pub fn copy_program(base: &GraphicsProgram, plane: Plane, vertex: vk::ShaderEXT, geometry: Option<vk::ShaderEXT>, pixel: vk::ShaderEXT, bind: CopyBind, pixel_left: bool) -> GraphicsProgram {
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let mut p = base.without_pixel();
    p.vertex = vertex;
    p.geometry = geometry;
    p.pixel = Some(pixel);
    p.denorm32_left[1] = pixel_left;
    p.mrt = [None; 8];
    p.mrt[0] = Some(if plane == Plane::Depth { MrtClass::Float } else { MrtClass::Uint });
    p.form = Some(copy_map(plane));
    p.copy = Some(bind);
    p
}

/// The Vulkan copy builder: the kernel's module, the vertex stage's module made again (in the draw's rasterizer forms when `params.pa` has a vertex part, and
/// with the rect geometry stage when `params.rect`), the extended interface and pipeline layout, the stage objects. Logs `form_ready copy` with the create time
/// (once per key, on the worker).
pub fn build_copy(vs: &FormSource, params: &CopyParams, base: &Arc<GraphicsProgram>, plane_set: &PlaneSet) -> Result<Arc<GraphicsProgram>, &'static str> {
    let (rect, kernel) = (params.rect, params.kernel);
    let objects = base.objects.ok_or(refusal::NO_SOURCE)?;
    let c = crate::gpu::vk::ctx();
    let d = c.direct.as_ref().ok_or(refusal::CREATE)?;
    // The rect geometry stage and the `Layer` input of a layered kernel both need the geometry capability (the device's own report).
    if kernel.arrayed && !d.offers_geometry() {
        return Err(refusal::COPY_LAYERED);
    }
    if rect {
        if !d.offers_geometry() {
            return Err(refusal::RECT_GEOMETRY);
        }
        if vs.tr.out.batched {
            return Err(refusal::RECT_BATCHED);
        }
    }
    let start = Instant::now();
    let fragment = rdna::kernels::plane_copy::fragment(kernel);
    let pixel_left = crate::gpu::spirv_code::float_check(&fragment)?;
    let fragment_words = crate::gpu::spirv_code::module_code_for_objects(&fragment);
    let offer = crate::gpu::offer::shader_current();
    if let Some(missing) = offer.as_ref().and_then(|offer| offer.module_missing(&fragment_words)) {
        return Err(missing.detail());
    }
    // The vertex module: the stage's own translation, or its translation in the draw's rasterizer forms (user clip planes, the programmable near plane, the
    // position transform), checked to bind as the stored stage does (`forms::translate_vertex_pa_with`).
    let vertex_module: Vec<u32> = if params.pa.vertex_part() {
        let facts = super::stagedecode::DeviceFacts::of_device();
        let (_, out) = super::forms::translate_vertex_pa_with(params.pa, vs, &facts.vs_out, |spec| crate::gpu::offer_modes::translate_stage(&vs.code.insts, &vs.tr.plan, spec))?;
        out.spirv
    } else {
        vs.tr.out.spirv.clone()
    };
    // The geometry stage of a rect list and the layer and viewport index it carries (`forms::rect_stages`, the rect form's own): the pixel kernel reads no
    // varying, so no pixel input is asked of the vertex stage and there are no barycentrics to make.
    let (vertex_module, geometry) = if rect {
        let rect_params = RectParams { ps_in_mask: 0, bary: None, provoking_last: params.provoking_last };
        let (v, g) = super::forms::rect_stages(vs, &vertex_module, &rect_params)?;
        (v, Some(g))
    } else {
        (vertex_module, None)
    };
    let vertex_left = crate::gpu::spirv_code::float_check(&vertex_module)?;
    let vertex_words = crate::gpu::spirv_code::module_code_for_objects(&vertex_module);
    if let Some(missing) = offer.as_ref().and_then(|offer| offer.module_missing(&vertex_words)) {
        return Err(missing.detail());
    }
    let geometry_words = match &geometry {
        Some(g) => {
            crate::gpu::spirv_code::float_check(g)?;
            let words = crate::gpu::spirv_code::module_code_for_objects(g);
            if let Some(missing) = offer.as_ref().and_then(|offer| offer.module_missing(&words)) {
                return Err(missing.detail());
            }
            Some(words)
        }
        None => None,
    };
    let subgroup = c.wants_subgroup32(vk::ShaderStageFlags::VERTEX).then_some(32);
    // The extended interface: the program's set layouts, then the plane's.
    let plane = plane_set.layout()?;
    let own = objects.interface();
    let mut sets = own.set_layouts.to_vec();
    sets.push(plane);
    let interface = crate::gpu::native_pass::direct::shaders::Interface { set_layouts: &sets, push_ranges: own.push_ranges, layout_generation: own.layout_generation };
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&sets).push_constant_ranges(own.push_ranges);
    let layout = unsafe { c.device.create_pipeline_layout(&info, None) }
        .map_err(super::hostlife::vk_lost("vkCreatePipelineLayout")).map_err(|_| refusal::CREATE)?;
    let made = unsafe { d.create_copy_form(&interface, &vertex_words, subgroup, geometry_words.as_deref(), &fragment_words) };
    let (vertex, gs, pixel) = match made {
        Ok(m) => m,
        Err(_) => {
            unsafe { c.device.destroy_pipeline_layout(layout, None) };
            return Err(refusal::CREATE);
        }
    };
    let mut p = copy_program(base, kernel.plane, vertex, gs, pixel, CopyBind { layout, set_layout: plane }, pixel_left);
    p.denorm32_left[0] = vertex_left;
    eprintln!("form_ready copy plane={:?} ms={} arrayed={} rect={rect} pa={:#06x} create_ms={:.2}", kernel.plane, kernel.ms, kernel.arrayed, params.pa.bits(), start.elapsed().as_micros() as f64 / 1000.0);
    Ok(Arc::new(p))
}
