//! The tessellation draw's sequence (rows COVVGT-0007 LS_EN, COVVGT-0008 HS_EN, COVVGT-0012 DYNAMIC_HS): what the engine records for one draw whose stage set
//! is `vgt::StageSet::Tess`, in the order Vulkan needs it.
//!
//! The hull pass is a compute dispatch (`hull.rs`), and Vulkan allows no dispatch inside a rendering instance, so a draw of `N` chunks is, for each chunk:
//! the open rendering instance ends, the chunk's words are uploaded (the pass's SGPR data and the generated stages' block, one upload), the hull pass
//! dispatches, a barrier makes its ring writes visible to the generated vertex and control stages and the game's domain program
//! (`Barrier::HullToDraw`), the draw of the chunk's patches records (the card's tessellator makes the vertices; the rendering instance begins again where
//! the draw's own group requires), and a second barrier makes the next chunk's ring writes wait for this chunk's reads (`Barrier::DrawToHull`). Per chunk:
//! one rendering end and begin, one upload, one dispatch, two barriers, one draw. The rings are the engine's (`rdna::translate::tess::RING_BYTES`, made
//! once); a draw whose patches fit the rings' groups is one chunk.
//!
//! The sequence is written against `Sink`, so the order is checked without a device (`tests`); the device's sink is in `draw.rs` where the draw's command
//! buffer, rendering group and uploads are.

#![allow(dead_code)]
use super::tess_form::{self, TessForm};
use rdna::translate::tess::RingPlan;

/// A direct draw whose vertex count is not a whole number of patches: the hardware's treatment of a partial patch is not in the sources the engine has
/// (VGT_PRIMITIVE_TYPE patch lists drop it in AMD's own driver, but no text states it), so the draw is refused rather than guessed.
pub const COUNT_NOT_WHOLE_PATCHES: &str = "tess_draw_count_not_whole_patches";
/// A draw with a first instance other than 0: the first stage's InstanceID would start there and the engine's block carries no base for it.
pub const FIRST_INSTANCE_UNPROVEN: &str = "tess_first_instance_unproven";
/// The patches of a draw, over all its instances, are more than 2^31: the generated stages count patches in 32 bits.
pub const PATCH_COUNT_OVER: &str = "tess_patch_count_over";

/// The pre-raster route a draw's registers select.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Route {
    Vertex,
    Geometry,
    Tess(TessForm),
}

/// The route of a draw: `vgt::gate`'s answer for the vertex form, unchanged. A draw the vertex gate refuses whose stage word names the tessellation set goes
/// to `vgt::tess_gate` when the caller gives a device (the route is on), and is refused by the same name the vertex gate gave when it does not; every
/// other refusal keeps its name and its order. Cost: the vertex gate's one compare for a vertex draw, nothing else; for a tessellation draw about thirty
/// register loads.
pub(in crate::gpu::native_frame) fn route(regs: &super::super::regs::Regs, indexed: bool, device: Option<&tess_form::TessDevice>) -> Result<Route, &'static str> {
    use super::vgt::{gate, stage_set, tess_gate, StageSet};
    match gate(regs, indexed) {
        Ok(StageSet::Geometry) => Ok(Route::Geometry),
        Ok(_) => Ok(Route::Vertex),
        Err(name) => match device {
            Some(device) if matches!(stage_set(super::super::targets::ctx(regs, 0x28B54)), Ok(StageSet::Tess)) => tess_gate(regs, indexed, device).map(Route::Tess),
            _ => Err(name),
        },
    }
}

/// A device that cannot run a tessellation draw (no shader objects, or a test device with none).
pub const DEVICE_UNSUPPORTED: &str = "tess_device_unsupported";
/// The device refused to make one of the engine's tessellation shader objects (a module it does not offer, or an out of memory).
pub const OBJECT_UNAVAILABLE: &str = "tess_object_unavailable";
/// The engine's rings could not be made (no device address, or the device ran out of memory).
pub const RING_ALLOC_FAILED: &str = "tess_ring_alloc_failed";

/// The engine's tessellation rings: one device-local buffer of `tess::RING_BYTES` with a device address, the off-chip ring first and the factor ring
/// after it (`hull_inputs` and the generated stages place both from this one address). Made on the first tessellation draw and kept for the process:
/// every draw's chunks reuse it behind the barriers of [`Barrier`]. Cost: one allocation of about 2.4 MiB, once.
pub struct EngineRings {
    pub address: u64,
    buffer: ash::vk::Buffer,
    memory: ash::vk::DeviceMemory,
}

impl EngineRings {
    /// Made on the device `crate::gpu::vk::ctx()` holds; `Err` names `RING_ALLOC_FAILED`.
    pub fn make() -> Result<EngineRings, &'static str> {
        let c = crate::gpu::vk::ctx();
        let usage = ash::vk::BufferUsageFlags::STORAGE_BUFFER | ash::vk::BufferUsageFlags::TRANSFER_DST;
        match c.device_buffer_addressed(rdna::translate::tess::RING_BYTES, usage) {
            Ok((buffer, memory, address)) if address != 0 => Ok(EngineRings { address, buffer, memory }),
            Ok((buffer, memory, _)) => {
                unsafe {
                    c.device.destroy_buffer(buffer, None);
                    c.device.free_memory(memory, None);
                }
                Err(RING_ALLOC_FAILED)
            }
            Err(_) => Err(RING_ALLOC_FAILED),
        }
    }
}

impl Drop for EngineRings {
    fn drop(&mut self) {
        let c = crate::gpu::vk::ctx();
        unsafe {
            c.device.destroy_buffer(self.buffer, None);
            c.device.free_memory(self.memory, None);
        }
    }
}

/// The 16-dword block the generated vertex and control stages read for one chunk (`rdna::translate::tess::B_*`): the factor ring's address, the groups
/// the rings hold, the slot sizes, the draw's patches per instance and the chunk's first patch, the form's tessellation level clamp, the domain
/// stage's SGPR data (the offset its program adds and its device address) and the off-chip ring's address. `ring` is the address of the engine's
/// rings buffer (`EngineRings::address`). Pure; sixteen stores.
pub fn draw_block(form: &TessForm, rings: RingPlan, ring: u64, domain_sgpr: (u32, u64), first_patch: u32, per_instance: u32) -> [u32; rdna::translate::tess::BLOCK_DWORDS as usize] {
    use rdna::translate::tess as t;
    let tf = ring + t::OC_RING_BYTES;
    let mut w = [0u32; t::BLOCK_DWORDS as usize];
    w[t::B_TF_LO] = tf as u32;
    w[t::B_TF_HI] = (tf >> 32) as u32;
    w[t::B_TF_SLOTS] = rings.groups;
    w[t::B_OC_SLOTS] = rings.groups;
    w[t::B_OC_SLOT_BYTES] = rings.oc_slot_bytes;
    w[t::B_PATCHES_PER_INSTANCE] = per_instance;
    w[t::B_FIRST_PATCH] = first_patch;
    w[t::B_HOS_MIN] = form.hos_min.to_bits();
    w[t::B_HOS_MAX] = form.hos_max.to_bits();
    w[t::B_SGPR_BASE] = domain_sgpr.0;
    w[t::B_SGPR_ADDR_LO] = domain_sgpr.1 as u32;
    w[t::B_SGPR_ADDR_HI] = (domain_sgpr.1 >> 32) as u32;
    w[t::B_OC_RING_LO] = ring as u32;
    w[t::B_OC_RING_HI] = (ring >> 32) as u32;
    w[t::B_TF_GROUP_BYTES] = rings.tf_group_bytes;
    w
}

/// What the draw asks for, from its packet: the vertices (or indices) it draws, its instances and the first instance, and where the first stage reads its ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub count: u32,
    pub instances: u32,
    pub first_instance: u32,
}

/// One tessellation draw's plan: its patches and how the engine's rings carry them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawPlan {
    /// The draw's patches over all its instances, and of one instance.
    pub total: u32,
    pub per_instance: u32,
    pub rings: RingPlan,
    /// The patches a thread group holds, and how many groups one chunk's rings carry.
    pub patches_per_group: u32,
    pub groups_per_chunk: u32,
}

/// The plan of a draw, or the refusal by name. `Ok(None)`: the draw makes no patch (a count under the patch size): no work, as a vertex draw with
/// no vertices is. Pure; about ten integer operations per draw.
pub fn plan(form: &TessForm, rings: RingPlan, shape: Shape) -> Result<Option<DrawPlan>, &'static str> {
    let cp = form.config.input_cp.max(1);
    if shape.first_instance != 0 {
        return Err(FIRST_INSTANCE_UNPROVEN);
    }
    if shape.count % cp != 0 {
        return Err(COUNT_NOT_WHOLE_PATCHES);
    }
    let per_instance = shape.count / cp;
    let Some(total) = per_instance.checked_mul(shape.instances.max(1)).filter(|&t| t < 1 << 31) else { return Err(PATCH_COUNT_OVER) };
    if total == 0 || shape.instances == 0 {
        return Ok(None);
    }
    Ok(Some(DrawPlan { total, per_instance, rings, patches_per_group: form.config.patches.max(1), groups_per_chunk: rings.groups.max(1) }))
}

impl DrawPlan {
    /// The chunks of the draw in order: `(first patch, patches)` each (`tess_form::chunks`).
    pub fn chunks(&self) -> impl Iterator<Item = (u32, u32)> {
        tess_form::chunks(self.total, self.patches_per_group, self.groups_per_chunk)
    }

    /// The patches of one instance when the draw has more than one instance (the patch id restarts), else 0 (the patch id is the draw's own).
    pub fn per_instance_word(&self, instances: u32) -> u32 {
        if instances > 1 { self.per_instance } else { 0 }
    }
}

/// The two barriers of a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Barrier {
    /// The hull pass wrote the rings: the generated vertex stage (reads the block), the generated control stage (reads the factors) and the domain program
    /// (reads the off-chip ring) read them.
    HullToDraw,
    /// The draw read the rings: the next chunk's (or draw's) hull pass writes them.
    DrawToHull,
}

/// The pipeline stages and accesses of a barrier, `(source stages, source access, destination stages, destination access)`. Vulkan, Synchronization and
/// Cache Control: a write is visible to a later read only through a memory dependency of the writing stage and access to the reading ones; an earlier read is
/// ordered before a later write by an execution dependency alone (a write after read hazard needs no memory dependency), so the second barrier's source
/// access is empty. Reads are `SHADER_READ` (the rings are read by physical storage buffer loads).
pub fn barrier_masks(b: Barrier) -> (ash::vk::PipelineStageFlags, ash::vk::AccessFlags, ash::vk::PipelineStageFlags, ash::vk::AccessFlags) {
    use ash::vk::{AccessFlags as A, PipelineStageFlags as S};
    let graphics = S::VERTEX_SHADER | S::TESSELLATION_CONTROL_SHADER | S::TESSELLATION_EVALUATION_SHADER;
    match b {
        Barrier::HullToDraw => (S::COMPUTE_SHADER, A::SHADER_WRITE, graphics, A::SHADER_READ),
        Barrier::DrawToHull => (graphics, A::empty(), S::COMPUTE_SHADER, A::SHADER_WRITE),
    }
}

/// Records a barrier into `cb`.
///
/// # Safety
/// `cb` must be recording on the device `crate::gpu::vk::ctx()` holds, outside a rendering instance (a pipeline barrier of this form may not sit inside one
/// without a self-dependency).
pub unsafe fn record_barrier(cb: ash::vk::CommandBuffer, b: Barrier) {
    let (src, src_access, dst, dst_access) = barrier_masks(b);
    let memory = ash::vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access);
    unsafe { crate::gpu::vk::ctx().device.cmd_pipeline_barrier(cb, src, dst, ash::vk::DependencyFlags::empty(), &[memory], &[], &[]) };
}

/// What the recording needs of the device, one call per step.
pub trait Sink {
    /// Ends the open rendering instance (a no-op when none is open): a hull dispatch and a pipeline barrier are recorded outside one.
    fn end_rendering(&mut self);
    /// Uploads the chunk's words (the pass's SGPR data, then the generated stages' block) and returns what the chunk's dispatch and draw need.
    fn upload(&mut self, chunk: Chunk) -> Result<(), &'static str>;
    /// Records the chunk's hull dispatch.
    fn hull(&mut self, chunk: Chunk) -> Result<(), &'static str>;
    fn barrier(&mut self, barrier: Barrier);
    /// Records the draw of the chunk's patches (beginning the rendering instance, binding the tessellation stages and the state first where the draw's
    /// group requires).
    fn draw(&mut self, chunk: Chunk) -> Result<(), &'static str>;
}

/// One chunk: its index, the first patch and the patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub index: u32,
    pub first: u32,
    pub patches: u32,
}

/// What the recording did: the chunks, and the barriers and uploads (the cost the draw reports).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recorded {
    pub chunks: u32,
    pub barriers: u32,
    pub uploads: u32,
}

/// Records every chunk of the plan in order. A refusal of a step ends the recording at that step: what was recorded stays (the chunks before it ran their
/// passes and drew), and the error is the refusal's name. Cost: per chunk the steps of `Sink`, the host side being about forty integer operations.
pub fn record<S: Sink>(sink: &mut S, plan: &DrawPlan) -> Result<Recorded, &'static str> {
    let mut done = Recorded::default();
    for (index, (first, patches)) in plan.chunks().enumerate() {
        let chunk = Chunk { index: index as u32, first, patches };
        sink.end_rendering();
        sink.upload(chunk)?;
        done.uploads += 1;
        sink.hull(chunk)?;
        sink.barrier(Barrier::HullToDraw);
        sink.draw(chunk)?;
        // The draw's rendering instance ends before the barrier (a barrier is recorded outside one).
        sink.end_rendering();
        sink.barrier(Barrier::DrawToHull);
        done.barriers += 2;
        done.chunks += 1;
    }
    Ok(done)
}

// ---- the lane's own recording --------------------------------------------------------------------------------------------------------

/// The shader objects the engine makes for a tessellation draw (`DrawDevice::tess_object`): the generated first stage (next stage the control stage), the
/// generated control stage (next stage the game's domain program) and the hull pass (a compute object).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    Vertex,
    Control,
    Hull,
}

/// A draw of the tessellation set that has a direct count and no index rewrite or ids table: the one thing the generated stages can take.
pub const ISSUE_UNSUPPORTED: &str = "tess_draw_issue_unsupported";
/// A tessellation draw whose two faces have different state (`drawstate::faces_differ`): each face is a draw of its own and the hull passes would run twice.
pub const TWO_FACED: &str = "tess_two_faced_state";
/// A tessellated draw requiring a split or scratch rendering for missing depth/stencil pages.
pub const FAULT_RENDERING_UNSUPPORTED: &str = "tess_fault_rendering_unsupported";
/// A tessellation draw of a program that is not the bindless form (the engine's generated stages read the fixed bindless interface).
pub const NOT_BINDLESS: &str = "tess_program_not_bindless";
/// A tessellation draw in a WhatIf survey: the survey keeps the gate's refusal (`vgt::gate`), the route is for the engine's own draws.
pub const WHAT_IF: &str = "tess_what_if_unavailable";

/// What one tessellation draw carries from its stage preparation to its chunks.
pub struct TessStep {
    pub form: TessForm,
    pub pass: std::sync::Arc<super::super::stagedecode::HullPass>,
    pub user_words: Vec<u32>,
    pub plan: DrawPlan,
    /// How the first stage reads its ids (`hull::Ids`).
    pub ids: super::super::hull::Ids,
    /// The instances of the draw (the patch id restarts per instance).
    pub instances: u32,
    /// The engine's rings (`EngineRings::address`).
    pub ring: u64,
    /// The chunk being recorded, the device addresses its uploads gave (`LaneSink::upload`), the generated first stage's draw block.
    pub chunk: Chunk,
    pub hull_sgpr: u64,
    pub block: u64,
    /// The engine's shader objects of the draw (`DrawDevice::tess_object`): the generated first and control stages and the hull pass, made at the first chunk.
    pub vs: ash::vk::ShaderEXT,
    pub tcs: ash::vk::ShaderEXT,
    pub hull_object: ash::vk::ShaderEXT,
}

impl TessStep {
    /// The generated first stage's block of the chunk in `self.chunk` (`draw_block`), uploaded to frame memory: its device address is what the chunk's draw
    /// pushes as the first stage's SGPR data (`self.block`). `domain_sgpr` is the device address of the domain program's SGPR data, which the block carries to
    /// the evaluation stage. Cost: one 64-byte upload.
    pub fn upload_block(&mut self, dev: &mut dyn super::DrawDevice, domain_sgpr: u64) -> Result<u64, &'static str> {
        let words = draw_block(&self.form, self.plan.rings, self.ring, (0, domain_sgpr), self.chunk.first, self.plan.per_instance_word(self.instances));
        let align = dev.min_storage_alignment().max(16);
        let at = dev.upload(&words, align)?;
        self.block = dev.address_of(at.buffer)? + at.offset;
        Ok(self.block)
    }
}

/// What a lane keeps for tessellation draws: the shader objects it asked the device for (by kind and what they are a function of), whether a draw since
/// the last hull pass has read the rings, and the draw's step while its chunks record. Empty and idle for every other draw.
#[derive(Default)]
pub struct TessLane {
    pub objects: std::collections::HashMap<(ObjectKind, u64), ash::vk::ShaderEXT>,
    pub ring_read: bool,
    pub step: Option<TessStep>,
    /// The form and hull pass the draw's stage preparation made (`run`), taken by `issue`.
    pub pending: Option<(TessForm, super::super::stagedecode::HullStage)>,
}

/// What `pre_chunk` records before a chunk's draw, in order (the same steps `record` takes, in the lane's own sequence: the draw is the lane's own draw
/// and the rings' write-after-read barrier is recorded at the next hull pass, which is the first command that needs it): the open rendering instance
/// ends, the barrier of the earlier chunk's reads (when a draw has read the rings since), the upload, the hull pass and the barrier that makes its
/// writes visible to the draw. `ring_read` is the lane's flag: set here, for the draw that follows. Cost: as `record`'s per-chunk steps without the draw.
pub fn pre_chunk<S: Sink>(sink: &mut S, ring_read: &mut bool, chunk: Chunk) -> Result<(), &'static str> {
    sink.end_rendering();
    if std::mem::take(ring_read) {
        sink.barrier(Barrier::DrawToHull);
    }
    sink.upload(chunk)?;
    sink.hull(chunk)?;
    sink.barrier(Barrier::HullToDraw);
    *ring_read = true;
    Ok(())
}

/// The lane's `Sink` for the steps before a draw (`pre_chunk`): the device calls, the frame memory for the chunk's words, the hull pass's own push block.
/// Its `draw` records nothing: the chunk's draw is the lane's own draw (`draw_checked`), recorded right after, with the state, the stages and the targets of
/// every other draw.
pub struct LaneSink<'a> {
    pub dev: &'a mut dyn super::DrawDevice,
    /// Ends the open rendering instance, if one is open (the lane's `pause_group`: the group stays, the next draw resumes it).
    pub end: &'a mut dyn FnMut(&mut dyn super::DrawDevice),
    pub cb: ash::vk::CommandBuffer,
    pub step: &'a mut TessStep,
    pub layout: ash::vk::PipelineLayout,
    pub hull: ash::vk::ShaderEXT,
    /// The draw's sequence number, queue and the refusal ring of the lane (`push_bindless_constants`).
    pub seq: u32,
    pub queue: u32,
    pub ring: u64,
}

impl Sink for LaneSink<'_> {
    fn end_rendering(&mut self) {
        (self.end)(&mut *self.dev);
    }

    fn upload(&mut self, chunk: Chunk) -> Result<(), &'static str> {
        use super::super::hull;
        let step = &mut *self.step;
        let align = self.dev.min_storage_alignment().max(16);
        let per_instance = step.plan.per_instance_word(step.instances);
        let ext = hull::ext_block(step.ring, step.ids);
        let ext_at = self.dev.upload(&ext, align)?;
        let ext_addr = self.dev.address_of(ext_at.buffer)? + ext_at.offset;
        let block = hull::hull_block(step.plan.rings, step.form.config, hull::Chunk { first: chunk.first, patches: chunk.patches, per_instance }, ext_addr);
        let data = hull::sgpr_data(&step.pass.plan, step.pass.hull.user, &step.user_words, &block)?;
        let sgpr_at = self.dev.upload(&data, align)?;
        step.hull_sgpr = self.dev.address_of(sgpr_at.buffer)? + sgpr_at.offset;
        step.chunk = chunk;
        Ok(())
    }

    fn hull(&mut self, chunk: Chunk) -> Result<(), &'static str> {
        use super::super::hull;
        // The hull pass's push block: the lane's own (sequence, queue, refusal ring, gate 0) with the SGPR data's address in the first stage slot.
        self.dev.push_bindless_constants(self.cb, self.layout, [0, 0], self.seq, self.queue, self.ring, 0, [self.step.hull_sgpr, 0]);
        let groups = hull::groups(self.step.form.config, hull::Chunk { first: chunk.first, patches: chunk.patches, per_instance: 0 });
        self.dev.hull_dispatch(self.cb, self.hull, self.layout, groups);
        Ok(())
    }

    fn barrier(&mut self, barrier: Barrier) {
        self.dev.tess_barrier(self.cb, barrier);
    }

    fn draw(&mut self, _chunk: Chunk) -> Result<(), &'static str> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::translate::tess::{Domain, LsHsConfig, Output, Spacing, TesModes};

    fn form(patches: u32, cp: u32) -> TessForm {
        TessForm {
            modes: TesModes { domain: Domain::Triangles, spacing: Spacing::FractionalOdd, output: Output::TrianglesCcw },
            config: LsHsConfig { patches, input_cp: cp, output_cp: cp },
            hos_min: 1.0,
            hos_max: 64.0,
            hull_wave32: false,
        }
    }

    fn rings(groups: u32) -> RingPlan {
        RingPlan { oc_slot_bytes: 4096, tf_group_bytes: 1360, groups }
    }

    #[derive(Default)]
    struct Log(Vec<String>);

    impl Sink for Log {
        fn end_rendering(&mut self) {
            self.0.push("end".into());
        }
        fn upload(&mut self, c: Chunk) -> Result<(), &'static str> {
            self.0.push(format!("upload {}", c.index));
            Ok(())
        }
        fn hull(&mut self, c: Chunk) -> Result<(), &'static str> {
            self.0.push(format!("hull {} {}+{}", c.index, c.first, c.patches));
            Ok(())
        }
        fn barrier(&mut self, b: Barrier) {
            self.0.push(format!("barrier {b:?}"));
        }
        fn draw(&mut self, c: Chunk) -> Result<(), &'static str> {
            self.0.push(format!("draw {} {}", c.index, c.patches));
            Ok(())
        }
    }

    /// Rows COVVGT-0007, 0008, 0012: what the lane records before each chunk's draw (`pre_chunk`): the rendering instance ends, the barrier of the earlier draw's
    /// reads of the rings comes only when a draw has read them since (the first chunk of the first draw has none, every later one has it, whichever draw it
    /// belongs to), then the upload, the hull pass and the barrier of its writes; no draw (the lane records its own). Made-up chunks, a recording sink.
    #[test]
    fn the_lane_records_each_chunk_in_the_same_order_as_the_route() {
        let mut log = Log::default();
        let mut ring_read = false;
        for index in 0..3 {
            pre_chunk(&mut log, &mut ring_read, Chunk { index, first: index * 255, patches: 255 }).unwrap();
            assert!(ring_read, "the draw that follows reads the rings");
        }
        let first = vec!["end".to_string(), "upload 0".into(), "hull 0 0+255".into(), "barrier HullToDraw".into()];
        let later = |i: u32| vec!["end".to_string(), "barrier DrawToHull".into(), format!("upload {i}"), format!("hull {i} {}+255", i * 255), "barrier HullToDraw".into()];
        assert_eq!(log.0, [first, later(1), later(2)].concat());
        // A draw that is not a tessellation draw leaves the flag as it was: the next chunk of the next tessellation draw still orders after the last read.
        let mut log = Log::default();
        pre_chunk(&mut log, &mut ring_read, Chunk { index: 0, first: 0, patches: 85 }).unwrap();
        assert_eq!(log.0[1], "barrier DrawToHull");
        // A failing step stops the order and names itself; the draw is not recorded.
        struct Fails;
        impl Sink for Fails {
            fn end_rendering(&mut self) {}
            fn upload(&mut self, _: Chunk) -> Result<(), &'static str> {
                Err("fixture_upload_failed")
            }
            fn hull(&mut self, _: Chunk) -> Result<(), &'static str> {
                unreachable!("no hull pass after a failed upload")
            }
            fn barrier(&mut self, _: Barrier) {}
            fn draw(&mut self, _: Chunk) -> Result<(), &'static str> {
                unreachable!("the lane's sink records no draw")
            }
        }
        let mut read = false;
        assert_eq!(pre_chunk(&mut Fails, &mut read, Chunk { index: 0, first: 0, patches: 1 }), Err("fixture_upload_failed"));
        assert!(!read, "a failed chunk read nothing");
    }

    /// Rows COVVGT-0007, 0008, 0012: the chunks of a draw record in order, each hull pass between the end of the earlier rendering instance and its own
    /// draw, with the two barriers around the draw.
    #[test]
    fn hull_chunks_and_barriers_record_in_order() {
        // The game's layout: 85 patches a group; 3 groups a chunk; 700 patches of one instance make 3 chunks (255, 255, 190).
        let f = form(85, 3);
        let p = plan(&f, rings(3), Shape { count: 700 * 3, instances: 1, first_instance: 0 }).unwrap().unwrap();
        assert_eq!((p.total, p.per_instance, p.patches_per_group, p.groups_per_chunk), (700, 700, 85, 3));
        let mut log = Log::default();
        let done = record(&mut log, &p).unwrap();
        assert_eq!(done, Recorded { chunks: 3, barriers: 6, uploads: 3 });
        let one = |i: u32, first: u32, n: u32| vec![
            "end".to_string(), format!("upload {i}"), format!("hull {i} {first}+{n}"), "barrier HullToDraw".into(), format!("draw {i} {n}"),
            "end".into(), "barrier DrawToHull".into(),
        ];
        let want: Vec<String> = [one(0, 0, 255), one(1, 255, 255), one(2, 510, 190)].concat();
        assert_eq!(log.0, want);
        // A draw that fits one chunk is one pass, one draw and two barriers.
        let p = plan(&f, rings(64), Shape { count: 85 * 3, instances: 1, first_instance: 0 }).unwrap().unwrap();
        let mut log = Log::default();
        assert_eq!(record(&mut log, &p).unwrap(), Recorded { chunks: 1, barriers: 2, uploads: 1 });
        assert_eq!(log.0, one(0, 0, 85));
        // Every chunk covers the draw once: the patches sum to the total, the firsts are contiguous.
        let p = plan(&f, rings(2), Shape { count: 1001 * 3, instances: 3, first_instance: 0 }).unwrap().unwrap();
        assert_eq!((p.total, p.per_instance), (3003, 1001));
        let mut next = 0;
        for (first, n) in p.chunks() {
            assert_eq!(first, next);
            assert!(n > 0 && n <= 170);
            next += n;
        }
        assert_eq!(next, 3003);
        assert_eq!((p.per_instance_word(3), p.per_instance_word(1)), (1001, 0));
        // A step that refuses ends the recording there: the chunks before it stay, the error is its name.
        struct Fails(Log);
        impl Sink for Fails {
            fn end_rendering(&mut self) { self.0.end_rendering() }
            fn upload(&mut self, c: Chunk) -> Result<(), &'static str> { self.0.upload(c) }
            fn hull(&mut self, c: Chunk) -> Result<(), &'static str> {
                if c.index == 1 { Err("tess_hull_resource_unsupported") } else { self.0.hull(c) }
            }
            fn barrier(&mut self, b: Barrier) { self.0.barrier(b) }
            fn draw(&mut self, c: Chunk) -> Result<(), &'static str> { self.0.draw(c) }
        }
        let p = plan(&f, rings(3), Shape { count: 700 * 3, instances: 1, first_instance: 0 }).unwrap().unwrap();
        let mut fails = Fails(Log::default());
        assert_eq!(record(&mut fails, &p), Err("tess_hull_resource_unsupported"));
        assert_eq!(fails.0 .0.len(), 7 + 2, "chunk 0 whole, chunk 1 up to its failed pass");
    }

    /// The barriers' masks: the first makes the hull pass's writes visible to the three stages that read the rings; the second orders those reads before
    /// the next pass's writes.
    #[test]
    fn the_barriers_name_the_stages_that_write_and_read_the_rings() {
        use ash::vk::{AccessFlags as A, PipelineStageFlags as S};
        let (src, src_access, dst, dst_access) = barrier_masks(Barrier::HullToDraw);
        assert_eq!((src, src_access), (S::COMPUTE_SHADER, A::SHADER_WRITE));
        assert_eq!(dst, S::VERTEX_SHADER | S::TESSELLATION_CONTROL_SHADER | S::TESSELLATION_EVALUATION_SHADER);
        assert_eq!(dst_access, A::SHADER_READ);
        let (src, src_access, dst, dst_access) = barrier_masks(Barrier::DrawToHull);
        assert_eq!((src, dst), (S::VERTEX_SHADER | S::TESSELLATION_CONTROL_SHADER | S::TESSELLATION_EVALUATION_SHADER, S::COMPUTE_SHADER));
        assert_eq!((src_access, dst_access), (A::empty(), A::SHADER_WRITE));
    }

    /// Row COVVGT-0007 ...: each refusal of a tessellation draw has its own name, from the draw's shape to its device.
    #[test]
    fn tess_draw_refusals_are_named() {
        use super::super::tess_form::{admit, TessDevice, DRAW_COUNT_ON_GPU, HS_PROGRAM_MISSING, LS_PROGRAM_UNREGISTERED, STAGE_NOT_OFFERED};
        let f = form(85, 3);
        let ok = Shape { count: 9, instances: 1, first_instance: 0 };
        assert!(plan(&f, rings(8), ok).unwrap().is_some());
        assert_eq!(plan(&f, rings(8), Shape { count: 10, ..ok }).err(), Some(COUNT_NOT_WHOLE_PATCHES));
        assert_eq!(plan(&f, rings(8), Shape { first_instance: 1, ..ok }).err(), Some(FIRST_INSTANCE_UNPROVEN));
        assert_eq!(plan(&f, rings(8), Shape { count: u32::MAX, instances: 4, ..ok }).err(), Some(PATCH_COUNT_OVER));
        assert_eq!(plan(&f, rings(8), Shape { count: 0, ..ok }), Ok(None));
        assert_eq!(plan(&f, rings(8), Shape { instances: 0, ..ok }), Ok(None));
        // The programs and the count: the game ships no first-stage program, so every game draw of the set ends here.
        assert_eq!(admit(0, 0x1000, false), Err(LS_PROGRAM_UNREGISTERED));
        assert_eq!(admit(0x1000, 0, false), Err(HS_PROGRAM_MISSING));
        assert_eq!(admit(0x1000, 0x2000, true), Err(DRAW_COUNT_ON_GPU));
        assert_eq!(admit(0x1000, 0x2000, false), Ok(()));
        // The device.
        let device = TessDevice { tessellation_shader: false, max_tessellation_generation_level: 64, max_tessellation_patch_size: 32 };
        assert_eq!(device.check(&f), Err(STAGE_NOT_OFFERED));
    }
}
