//! LOD statistics feedback, the engine's side (`rdna::translate::lodfeed` is the translator's): what the private LOD_STATS packet
//! (`sceAgcDcbGetLodStats`) answers.
//!
//! * The device offer: whether a stage kind may be translated with the feedback (`DeviceReport`, from Vulkan features and properties
//!   alone, never a card, vendor or driver name). A device that does not offer it gets no feedback in that stage kind, and a counted
//!   T# bound there is the named stop `lod_stats_subgroup_not_offered`.
//! * The feedback buffer: one device buffer for the session (`feed`), its address in the SGPR data of every stage translated with the
//!   feedback, reset by the resolve kernel at each packet.
//! * The interval: the named reasons since the last packet that the counters cannot be trusted (`Interval`). A draw or dispatch that
//!   binds a counted T# it cannot count, notes one; the packet then resets the buffer and writes nothing.
//! * The packet: the flags, alignment and size the source gives a meaning (`plan_packet`), the push constants and the dispatch of the
//!   resolve kernel (`record`), and a CPU mirror of the kernel's arithmetic for the tests (`cpu_resolve`).
//!
//! Per frame cost: nothing for a stage that binds no counted T#. Per bound T#: one bit test of a decoded word; counted: one info word and
//! a few comparisons. Per sampler resource of a stage with feedback: one hash lookup (the decode of the S# is made once per distinct S#).
//! Per packet: one 256-invocation dispatch, two barriers, about 10 KB of traffic.

use super::hostlife::vk_lost;
use super::issue::seam::BufRef;
use crate::gpu::desc::Tsharp;
use ash::vk;
use parking_lot::Mutex;
use rdna::translate::lodfeed as lf;
use rdna::translate::Stage;
use std::collections::HashMap;
use std::sync::OnceLock;

pub use lf::name;

/// The packet's flags the source gives a meaning (PAL `PM4_ME_GET_LOD_STATS`: interval bits 2..9, reset_cnt 10..17, reset_force 18,
/// report_and_reset 19, cache_policy 28..29): report and reset, with any cache policy (a hint: the bytes written are the same).
pub const FLAGS_REPORT_AND_RESET: u32 = 1 << 19;
pub const FLAGS_CACHE_POLICY: u32 = 3 << 28;

// ---------------------------------------------------------------------------------------------------------------------------------
// The device offer
// ---------------------------------------------------------------------------------------------------------------------------------

/// What the device reports (Vulkan `VkPhysicalDeviceFeatures` and `VkPhysicalDeviceSubgroupProperties`), as plain facts so that a test
/// can make up a report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceReport {
    /// `supportedOperations` has BASIC, BALLOT and ARITHMETIC.
    pub subgroup_basic: bool,
    pub subgroup_ballot: bool,
    pub subgroup_arithmetic: bool,
    /// `supportedStages` has the vertex, fragment and compute stage.
    pub subgroup_stages: [bool; 3],
    /// `vertexPipelineStoresAndAtomics` and `fragmentStoresAndAtomics`.
    pub vertex_stores: bool,
    pub fragment_stores: bool,
    /// `shaderInt64` and buffer device addresses (the fixed layout's own needs).
    pub int64: bool,
    pub addresses: bool,
}

/// The offer a report gives (`lf::LodOffer`): per stage kind the stores and the subgroup operations the feedback needs.
pub fn offer(r: &DeviceReport) -> lf::LodOffer {
    lf::LodOffer {
        subgroup_ops: r.subgroup_basic && r.subgroup_ballot && r.subgroup_arithmetic,
        subgroup_stages: r.subgroup_stages,
        // (A compute shader has stores and atomics always.)
        stores: [r.vertex_stores, r.fragment_stores, true],
        addresses: r.int64 && r.addresses,
    }
}

/// The process's device report (all off before Vulkan is up).
pub fn device_report() -> DeviceReport {
    let Some(c) = crate::gpu::vk::try_ctx() else { return DeviceReport::default() };
    let core = unsafe { c.instance.get_physical_device_features(c.pdev) };
    let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
    unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut p2) };
    let ops = sg.supported_operations;
    let stage = |s: vk::ShaderStageFlags| sg.supported_stages.contains(s);
    DeviceReport {
        subgroup_basic: ops.contains(vk::SubgroupFeatureFlags::BASIC),
        subgroup_ballot: ops.contains(vk::SubgroupFeatureFlags::BALLOT),
        subgroup_arithmetic: ops.contains(vk::SubgroupFeatureFlags::ARITHMETIC),
        subgroup_stages: [stage(vk::ShaderStageFlags::VERTEX), stage(vk::ShaderStageFlags::FRAGMENT), stage(vk::ShaderStageFlags::COMPUTE)],
        vertex_stores: core.vertex_pipeline_stores_and_atomics != 0,
        fragment_stores: core.fragment_stores_and_atomics != 0,
        int64: core.shader_int64 != 0,
        addresses: c.device_addresses,
    }
}

/// The process's offer, asked once after Vulkan is up (a function of reported features only).
pub fn device_offer() -> lf::LodOffer {
    static OFFER: OnceLock<lf::LodOffer> = OnceLock::new();
    if crate::gpu::vk::try_ctx().is_none() {
        return lf::LodOffer::default();
    }
    *OFFER.get_or_init(|| offer(&device_report()))
}

/// Whether a stage of `stage` kind, with this code, is translated with the feedback (`Spec::lod_stats`): the stored form is the fixed
/// layout, the code has a sampling form the feedback counts, and the device offers what the feedback needs for the stage kind. One
/// source for the stage decode and the store tool, so that their specs (and keys) agree.
pub fn stage_wants(offer: &lf::LodOffer, fixed_form: bool, code: &[rdna::Inst], stage: Stage) -> bool {
    fixed_form && offer.of(stage) && lf::has_handled_form(code, stage)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The interval
// ---------------------------------------------------------------------------------------------------------------------------------

/// The reasons, since the last packet, that what the counters hold is not what the card would have counted. Each is a name from
/// [`name`]. Few and distinct: a cap keeps a pathological frame from growing it.
#[derive(Debug, Default)]
pub struct Interval {
    taints: Vec<&'static str>,
}

/// The most distinct names one interval keeps.
const TAINT_CAP: usize = 32;

impl Interval {
    pub fn note(&mut self, why: &'static str) {
        if self.taints.len() < TAINT_CAP && !self.taints.contains(&why) {
            self.taints.push(why);
        }
    }

    pub fn take(&mut self) -> Vec<&'static str> {
        std::mem::take(&mut self.taints)
    }

    #[cfg(test)]
    pub fn is_clean(&self) -> bool {
        self.taints.is_empty()
    }
}

static INTERVAL: Mutex<Interval> = Mutex::new(Interval { taints: Vec::new() });

/// Notes a taint of the process's interval (the draw or dispatch that bound a counted T# it cannot count).
pub fn taint(why: &'static str) {
    INTERVAL.lock().note(why);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The packet
// ---------------------------------------------------------------------------------------------------------------------------------

/// What one packet does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketPlan {
    /// The game's buffer.
    pub game: u64,
    /// The kernel writes the game's entries (the interval is clean on the CPU). Otherwise it only resets the feedback buffer.
    pub write: bool,
    /// The taints of the interval, in the order they were noted.
    pub taints: Vec<&'static str>,
}

/// The packet's decision (PAL `PM4_ME_GET_LOD_STATS`, the game's own reader eboot 0xac91ff, 0xac9209): `Ok(None)` for no buffer; a named
/// skip for flags, alignment or size no source gives a meaning; else the plan, taking the interval's taints (a skipped packet leaves
/// them and the feedback buffer as they were).
pub fn plan_packet(iv: &mut Interval, addr: u64, size: u32, flags: u32) -> Result<Option<PacketPlan>, &'static str> {
    if addr == 0 {
        return Ok(None);
    }
    if flags & !FLAGS_CACHE_POLICY != FLAGS_REPORT_AND_RESET {
        return Err(name::FLAGS);
    }
    // PAL: base_lo holds address bits 6..31, so bits 0..5 are not part of it.
    if addr & 0x3F != 0 {
        return Err(name::BUFFER_UNALIGNED);
    }
    if u64::from(size) < lf::GAME_BYTES {
        return Err(name::BUFFER_TOO_SMALL);
    }
    let taints = iv.take();
    Ok(Some(PacketPlan { game: addr, write: taints.is_empty(), taints }))
}

/// The process's packet decision.
pub fn plan_process_packet(addr: u64, size: u32, flags: u32) -> Result<Option<PacketPlan>, &'static str> {
    plan_packet(&mut INTERVAL.lock(), addr, size, flags)
}

/// The sink a reader's LOD_STATS packet goes to (the live engine's queue: the kernel is recorded in the queue's stream).
pub trait LodSink: Send + Sync {
    /// One packet. Ok: the work is in the stream. Err: not done (named; nothing of the game's buffer was written).
    fn lod_stats(&self, addr: u64, size: u32, flags: u32) -> Result<(), &'static str>;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The feedback buffer and the kernel (the device)
// ---------------------------------------------------------------------------------------------------------------------------------

/// The session's feedback buffer.
pub struct Feed {
    #[allow(dead_code)]
    pub buffer: vk::Buffer,
    #[allow(dead_code)]
    memory: vk::DeviceMemory,
    pub address: u64,
}

// SAFETY: plain Vulkan handles of a buffer that lives for the process.
unsafe impl Send for Feed {}
unsafe impl Sync for Feed {}

static FEED: OnceLock<Result<Feed, &'static str>> = OnceLock::new();

/// The feedback buffer, made at its first ask (the device must offer addresses). Its levels start at 15 and its counts at 0.
pub fn feed() -> Result<&'static Feed, &'static str> {
    FEED.get_or_init(make_feed).as_ref().map_err(|e| *e)
}

/// The feedback buffer's address for the SGPR data (0: none, a stage then counts nothing and its counted T# are tainted).
pub fn feed_address() -> u64 {
    feed().map_or(0, |f| f.address)
}

fn make_feed() -> Result<Feed, &'static str> {
    let c = crate::gpu::vk::try_ctx().ok_or(name::UNAVAILABLE)?;
    if !c.device_addresses {
        return Err(name::UNAVAILABLE);
    }
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
    let (buffer, memory, address) = c.device_buffer_addressed(lf::FEED_BYTES, usage).map_err(|e| {
        crate::warn!("native_frame: the LOD feedback buffer could not be made: {e}");
        name::UNAVAILABLE
    })?;
    if address == 0 {
        return Err(name::UNAVAILABLE);
    }
    // The starting state, once, with a command of its own: every level 15, everything else 0. (The draws that count before the first packet
    // find it so; the kernel makes the same state again after each packet.)
    let done = unsafe {
        let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(vk_lost("vkCreateCommandPool")).map_err(|_| name::UNAVAILABLE)?;
        let r = (|| {
            let cb = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|_| ())?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|_| ())?;
            let ok = (|| {
                c.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")).map_err(|_| ())?;
                c.device.cmd_fill_buffer(cb, buffer, 0, lf::FEED_BYTES, 0);
                c.device.cmd_fill_buffer(cb, buffer, 4 * u64::from(lf::FEED_MIPS_AT), 4 * u64::from(lf::FEED_BANKS), lf::NO_MIP);
                c.device.end_command_buffer(cb).map_err(vk_lost("vkEndCommandBuffer")).map_err(|_| ())?;
                c.submit(cb, &[], &[], fence).map_err(|_| ())?;
                c.device.wait_for_fences(&[fence], true, 30_000_000_000).map_err(vk_lost("vkWaitForFences")).map_err(|_| ())
            })();
            c.device.destroy_fence(fence, None);
            ok
        })();
        c.device.destroy_command_pool(pool, None);
        r
    };
    if done.is_err() {
        return Err(name::UNAVAILABLE);
    }
    Ok(Feed { buffer, memory, address })
}

struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

fn pipe() -> Result<&'static Pipe, &'static str> {
    use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
    static PIPE: OnceLock<Result<Pipe, String>> = OnceLock::new();
    PIPE.get_or_init(|| {
        let c = crate::gpu::vk::ctx();
        if !c.device_addresses {
            return Err("no buffer device addresses".to_string());
        }
        unsafe {
            let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 4 * lf::KERNEL_PC_DWORDS }];
            let layout = c.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None).map_err(vk_lost("vkCreatePipelineLayout")).map_err(|e| format!("lod resolve layout: {e}"))?;
            let code = lf::lod_resolve_kernel();
            let module = c.device.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Exec).map_err(|e| format!("lod resolve module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            // The engine's own fixed pipeline, made once (no pipeline cache file of the old front end).
            let pipeline = c.device.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Exec).map_err(|(_, e)| format!("lod resolve pipeline: {e}"));
            c.device.destroy_shader_module(module, None);
            Ok(Pipe { pipeline: pipeline?[0], layout })
        }
    })
    .as_ref()
    .map_err(|e| {
        crate::warn!("native_frame: the LOD resolve kernel is unavailable: {e}");
        name::UNAVAILABLE
    })
}

/// Whether the packet's kernel can run: the feedback buffer and the pipeline exist (the device offers addresses). Asked before anything is
/// recorded, so that a packet that cannot be done leaves the stream as it was.
pub fn ready() -> Result<(), &'static str> {
    feed()?;
    pipe()?;
    Ok(())
}

/// The kernel's push constants for a packet (`lf::KERNEL_PC_DWORDS`): game address, feed address, write, refusal ring address, detail.
pub fn push_words(game: u64, feed: u64, write: bool, ring: u64, detail: u32) -> [u32; lf::KERNEL_PC_DWORDS as usize] {
    [game as u32, (game >> 32) as u32, feed as u32, (feed >> 32) as u32, u32::from(write), ring as u32, (ring >> 32) as u32, detail]
}

/// Records the resolve kernel into `cb` for the game's buffer `dst` (its place in the arena): a barrier from every earlier write to the
/// kernel's reads and writes, the dispatch, a barrier from the kernel to every later use. The caller has ordered the CP operation and
/// noted the write of `dst`. `ring`: the refusal ring's address (0: none, a device taint is then not named). Err: no kernel or no buffer.
pub fn record(cb: vk::CommandBuffer, dst: &BufRef, plan: &PacketPlan, ring: u64, detail: u32) -> Result<(), &'static str> {
    let c = crate::gpu::vk::ctx();
    let feed = feed()?;
    let pipe = pipe()?;
    let base = c.buffer_address(dst.buffer);
    if base == 0 {
        return Err(name::BUFFER_UNPLACED);
    }
    let pc: Vec<u8> = push_words(base + dst.offset, feed.address, plan.write, ring, detail).iter().flat_map(|w| w.to_le_bytes()).collect();
    let before = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
    let after = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe {
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
        c.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
        c.device.cmd_push_constants(cb, pipe.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        c.device.cmd_dispatch(cb, 1, 1, 1);
        c.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
    }
    Ok(())
}

/// The refusal ring's name of the kernel's entry (`ring::code_name`, code [`lf::CODE_LOD_STATS_TAINT`]): its `extra` holds the taint bits
/// (`lf::TAINT_NEAREST_TIE` the only one so far).
pub fn ring_name(code: u32) -> Option<&'static str> {
    (code == lf::CODE_LOD_STATS_TAINT).then_some(name::NEAREST_TIE)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// What a draw or dispatch writes for the stage's images and samplers
// ---------------------------------------------------------------------------------------------------------------------------------

/// What a stage's code does with one image resource, for the feedback (from its sampling instructions, `lf::lod_form`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResForm {
    /// Some instruction of a handled form reads it (the feedback counts it when the stage is translated with it).
    pub handled: bool,
    /// Some handled form reads it by the Vulkan chain (bias, explicit LOD, lz): the view's minimum LOD is read as a float.
    pub chain: bool,
    /// The first instruction form that reads it that no rule counts (the name of its refusal).
    pub refused: Option<&'static str>,
}

/// Each plan resource's forms, by its index (an empty list for a program with no image resource). An image resource gets what the
/// instructions that read it do; a sampler resource, `chain` when a form that reads the sampler's LOD values (bias, explicit LOD, lz) uses it.
pub fn forms_by_resource(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, stage: Stage) -> Vec<ResForm> {
    let mut out = vec![ResForm::default(); plan.resources.len()];
    for i in insts {
        let Some(name) = i.name() else { continue };
        let Some(&(r, smp)) = plan.inst_res.get(&i.pc) else { continue };
        // MIMG DIM 6 and 7: the multisampled 2D types (`translate::dims_of_mimg`).
        let msaa = i.mimg_dim() >= 6;
        let chain = match lf::lod_form(name, stage, msaa) {
            lf::LodForm::NotImage => continue,
            lf::LodForm::Refused(why) => {
                if let Some(slot) = out.get_mut(r) {
                    slot.refused.get_or_insert(why);
                }
                continue;
            }
            f => f != lf::LodForm::Implicit,
        };
        if let Some(slot) = out.get_mut(r) {
            slot.handled = true;
            slot.chain |= chain;
        }
        if let (true, Some(s)) = (chain, smp) {
            if let Some(slot) = out.get_mut(s) {
                slot.chain = true;
            }
        }
    }
    out
}

/// How a stage stands to the feedback when a draw or dispatch binds its images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageLod {
    /// Translated with the feedback, and the feedback buffer's address is given.
    On,
    /// Translated with the feedback, but the engine made no feedback buffer.
    NoFeed,
    /// Translated without it: `offered` is whether the device offers it for the stage kind (no: the device lacks the subgroup operations or
    /// the stores; yes: the stored translation is of another form, or the code has no handled form).
    Off { offered: bool },
}

impl StageLod {
    /// The stage's standing from its translation (`Spec::lod_stats`), the feedback address it will be given and the device's offer for its kind.
    pub fn of(translated: bool, feed: u64, offered: bool) -> StageLod {
        match (translated, feed != 0) {
            (true, true) => StageLod::On,
            (true, false) => StageLod::NoFeed,
            (false, _) => StageLod::Off { offered },
        }
    }
}

/// What the feedback does with one bound T#: its info word (0: not counted, or not counted by this stage) and the taint the draw notes.
///
/// * not counted (T# word 5 bit 25 clear): `(0, None)`, nothing else is looked at;
/// * the info word's minimum LOD is the T# MIN_LOD as the view takes it, ABSOLUTE (counted from the image's level 0: `images::view_min_lod`),
///   so the shader's `d = max(clamp(lambda, 0, q), minLod)` is Vulkan's `d' = max(level_base + clamp(lambda, 0, q), minLod)` exactly
///   because `level_base` (BASE_LEVEL) is 0 here; the next rule keeps it so;
/// * a counted view with BASE_LEVEL other than 0: `BASE_LEVEL` (whether a counter is absolute or relative to the base level is in no source);
/// * a counted view of more than 15 levels: `LEVEL_15` (the game reads 15 as none);
/// * read by a form no rule counts: that form's refusal;
/// * read by a handled form in a stage without the feedback: the device's `SUBGROUP_NOT_OFFERED` when it does not offer it, else
///   `FORM_NOT_FIXED` (and `UNAVAILABLE` where the stage has it but the engine made no buffer);
/// * a view minimum LOD with a fraction, read by a chain form: `VIEW_MIN_LOD_FRACTION` (Vulkan lets the device take the float or its
///   integer).
pub fn tsharp_info(t: &Tsharp, form: &ResForm, stage: StageLod) -> (u32, Option<&'static str>) {
    if (t.raw[5] >> 25) & 1 == 0 {
        return (0, None);
    }
    if t.base_level != 0 {
        return (0, Some(name::BASE_LEVEL));
    }
    let levels = t.last_level.saturating_sub(t.base_level) + 1;
    if levels > 15 {
        return (0, Some(name::LEVEL_15));
    }
    let info = lf::info_word(t.raw[6] & lf::INFO_BANK_MASK, levels, t.min_lod.min(0xFFF));
    if let Some(why) = form.refused {
        return (info, Some(why));
    }
    if form.handled && stage != StageLod::On {
        return (0, Some(match stage {
            StageLod::NoFeed => name::UNAVAILABLE,
            StageLod::Off { offered: true } => name::FORM_NOT_FIXED,
            _ => name::SUBGROUP_NOT_OFFERED,
        }));
    }
    if form.handled && form.chain && t.min_lod & 0xFF != 0 {
        return (info, Some(name::VIEW_MIN_LOD_FRACTION));
    }
    (info, None)
}

/// A counted T# bound to a dispatch: the stored compute programs are the frozen set (`direct::store::compute::native_spec`), translated without the
/// feedback, so what such a dispatch samples is not counted. Named (`FORM_NOT_FIXED`), never counted as nothing: the interval is tainted.
pub fn taint_compute_image(t: &Tsharp) {
    if (t.raw[5] >> 25) & 1 != 0 {
        taint(name::FORM_NOT_FIXED);
    }
}

/// The sampler info of an S# (`lf::sampler_info`): the values the engine's `VkSamplerCreateInfo` has for it (`rres_sampler::create_info`),
/// asked once for each distinct S# and kept. None: the S# does not decode (the draw refuses it by its own name).
pub fn sampler_words(s: &[u32; 4]) -> Option<[u32; 4]> {
    static MEMO: Mutex<Option<HashMap<[u32; 4], Option<[u32; 4]>>>> = Mutex::new(None);
    if let Some(found) = MEMO.lock().as_ref().and_then(|m| m.get(s).copied()) {
        return found;
    }
    let c = crate::gpu::vk::try_ctx()?;
    use crate::gpu::native_pass::rres_sampler as rs;
    let caps = rs::SamplerCaps {
        mirror_once: crate::gpu::vk::mirror_clamp(),
        max_lod_bias: c.limits.max_sampler_lod_bias,
        max_anisotropy: c.limits.max_sampler_anisotropy,
        anisotropy: crate::gpu::vk::sampler_anisotropy(),
        non_seamless: crate::gpu::vk::non_seamless_cube(),
    };
    let made = rs::decode_for(*s, false, caps, rs::SampleUses::default()).ok().map(|spec| {
        let ci = rs::create_info(&spec);
        lf::sampler_info(ci.mip_lod_bias, ci.min_lod, ci.max_lod, c.limits.max_sampler_lod_bias, ci.mipmap_mode == vk::SamplerMipmapMode::NEAREST)
    });
    MEMO.lock().get_or_insert_with(HashMap::new).insert(*s, made);
    made
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The CPU mirror of the shader and the kernel (tests)
// ---------------------------------------------------------------------------------------------------------------------------------

/// The feedback buffer as dwords (`lf::FEED_DWORDS`): the starting state.
#[cfg(test)]
pub fn fresh_feed() -> Vec<u32> {
    let mut v = vec![0u32; lf::FEED_DWORDS as usize];
    v[..lf::FEED_BANKS as usize].fill(lf::NO_MIP);
    v
}

/// What the translated sample adds for a subgroup: its finest level `mip` and `n` samples to `bank`'s count slot `slot`.
#[cfg(test)]
pub fn cpu_record(feed: &mut [u32], bank: u32, mip: u32, n: u32, slot: u32) {
    let m = &mut feed[(lf::FEED_MIPS_AT + bank) as usize];
    *m = (*m).min(mip);
    let c = &mut feed[(lf::FEED_COUNTS_AT + lf::FEED_BANKS * slot + bank) as usize];
    let (sum, wrapped) = c.overflowing_add(n);
    *c = sum;
    if wrapped {
        feed[(lf::FEED_OVERFLOW_AT + bank / 32) as usize] |= 1 << (bank % 32);
    }
}

/// The kernel's arithmetic on the CPU: the game's buffer (`lf::GAME_BYTES` as dwords) gets the high dword of each bank's entry when `write`
/// is set and the device's taint word is clear, the feedback buffer is reset. Returns whether the device taint word was set while the
/// packet would have written (the kernel then names it in the refusal ring).
#[cfg(test)]
pub fn cpu_resolve(feed: &mut [u32], game: &mut [u32], write: bool) -> bool {
    let taint = feed[lf::FEED_TAINT_AT as usize];
    let do_write = write && taint == 0;
    for bank in 0..lf::FEED_BANKS {
        if do_write {
            let mip = feed[(lf::FEED_MIPS_AT + bank) as usize];
            let sum: u64 = (0..lf::FEED_SLOTS).map(|s| u64::from(feed[(lf::FEED_COUNTS_AT + lf::FEED_BANKS * s + bank) as usize])).sum();
            let overflow = feed[(lf::FEED_OVERFLOW_AT + bank / 32) as usize] >> (bank % 32) & 1 != 0;
            let at = (lf::GAME_HEADER_BYTES / 4 + 2 * u64::from(bank) + 1) as usize;
            game[at] = lf::entry_high_word(game[at], mip, sum, overflow);
        }
    }
    let named = taint != 0 && write;
    feed.copy_from_slice(&fresh_feed());
    named
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> DeviceReport {
        DeviceReport {
            subgroup_basic: true,
            subgroup_ballot: true,
            subgroup_arithmetic: true,
            subgroup_stages: [true; 3],
            vertex_stores: true,
            fragment_stores: true,
            int64: true,
            addresses: true,
        }
    }

    #[test]
    fn a_made_up_device_report_decides_the_offer_by_stage_kind() {
        let all = offer(&full());
        for s in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            assert!(all.of(s), "{s:?}");
        }
        // No ballot, no arithmetic, no basic: no stage.
        let strips: [fn(&mut DeviceReport); 3] = [|r| r.subgroup_ballot = false, |r| r.subgroup_arithmetic = false, |r| r.subgroup_basic = false];
        for strip in strips {
            let mut r = full();
            strip(&mut r);
            let o = offer(&r);
            assert!(![Stage::Vertex, Stage::Fragment, Stage::Compute].iter().any(|s| o.of(*s)), "{r:?}");
        }
        // A stage missing from the subgroup stages, or its stores: only that kind.
        let mut r = full();
        r.subgroup_stages[1] = false;
        let o = offer(&r);
        assert!(o.of(Stage::Vertex) && !o.of(Stage::Fragment) && o.of(Stage::Compute));
        let mut r = full();
        r.fragment_stores = false;
        let o = offer(&r);
        assert!(o.of(Stage::Vertex) && !o.of(Stage::Fragment) && o.of(Stage::Compute));
        let mut r = full();
        r.vertex_stores = false;
        assert!(!offer(&r).of(Stage::Vertex) && offer(&r).of(Stage::Fragment));
        // No device addresses or no 64-bit integers: none.
        let mut r = full();
        r.addresses = false;
        assert!(!offer(&r).of(Stage::Fragment));
        let mut r = full();
        r.int64 = false;
        assert!(!offer(&r).of(Stage::Fragment));
        // The empty report (no device yet) offers nothing.
        assert!(!offer(&DeviceReport::default()).of(Stage::Compute));
    }

    #[test]
    fn the_packet_flags_table() {
        let game = 0x4_0000_0000u64;
        let ok = |flags: u32| plan_packet(&mut Interval::default(), game, 0x1000, flags);
        // Report and reset with any cache policy: handled.
        for policy in 0..4u32 {
            let p = ok(FLAGS_REPORT_AND_RESET | policy << 28).expect("handled").expect("a plan");
            assert_eq!((p.game, p.write, p.taints.len()), (game, true, 0), "policy {policy}");
        }
        // Every other bit of interval (2..9), reset_cnt (10..17), force (18), and the report bit itself clear: named.
        for bit in (2..=18).chain([0, 1, 20, 27, 30, 31]) {
            assert_eq!(ok(FLAGS_REPORT_AND_RESET | 1 << bit), Err(name::FLAGS), "bit {bit}");
        }
        assert_eq!(ok(0), Err(name::FLAGS));
        assert_eq!(ok(FLAGS_CACHE_POLICY), Err(name::FLAGS));
        // No buffer: nothing, and no flag is looked at.
        assert_eq!(plan_packet(&mut Interval::default(), 0, 0, 0), Ok(None));
        // The base is 64-byte aligned (PAL base_lo bits 6..31), the buffer holds every bank's entry.
        for low in [1u64, 4, 8, 0x20, 0x3F] {
            assert_eq!(plan_packet(&mut Interval::default(), game + low, 0x1000, FLAGS_REPORT_AND_RESET), Err(name::BUFFER_UNALIGNED), "{low:#x}");
        }
        assert_eq!(plan_packet(&mut Interval::default(), game + 0x40, 0x1000, FLAGS_REPORT_AND_RESET).map(|p| p.is_some()), Ok(true));
        assert_eq!(plan_packet(&mut Interval::default(), game, lf::GAME_BYTES as u32 - 1, FLAGS_REPORT_AND_RESET), Err(name::BUFFER_TOO_SMALL));
        assert_eq!(plan_packet(&mut Interval::default(), game, lf::GAME_BYTES as u32, FLAGS_REPORT_AND_RESET).map(|p| p.is_some()), Ok(true));
    }

    #[test]
    fn a_taint_of_the_interval_makes_the_packet_reset_only_and_names_it() {
        let mut iv = Interval::default();
        iv.note(name::GRADIENT);
        iv.note(name::GRADIENT);
        iv.note(name::BASE_LEVEL);
        // A skipped packet leaves the taints.
        assert_eq!(plan_packet(&mut iv, 0x4_0000_0000, 0x1000, 0), Err(name::FLAGS));
        assert!(!iv.is_clean());
        let p = plan_packet(&mut iv, 0x4_0000_0000, 0x1000, FLAGS_REPORT_AND_RESET).unwrap().unwrap();
        assert!(!p.write);
        assert_eq!(p.taints, vec![name::GRADIENT, name::BASE_LEVEL]);
        // The packet took them: the next interval is clean.
        assert!(iv.is_clean());
        assert!(plan_packet(&mut iv, 0x4_0000_0000, 0x1000, FLAGS_REPORT_AND_RESET).unwrap().unwrap().write);
    }

    fn game_words() -> Vec<u32> {
        // Entries start at 0x40: a bank's low dword holds a marker, its high dword the bits 60..63 the game's own code may have set.
        let mut g = vec![0u32; (lf::GAME_BYTES / 4) as usize];
        for b in 0..lf::FEED_BANKS as usize {
            g[16 + 2 * b] = 0xA5A5_0000 | b as u32;
            g[16 + 2 * b + 1] = 0xF000_0000;
        }
        g
    }

    #[test]
    fn the_resolved_entries_are_the_games_layout() {
        let mut feed = fresh_feed();
        let mut game = game_words();
        // Bank 7 sampled at levels 3 and 5 (by two subgroups), 40 and 24 invocations; bank 200 level 0, 1 invocation.
        cpu_record(&mut feed, 7, 5, 40, 0);
        cpu_record(&mut feed, 7, 3, 24, 5);
        cpu_record(&mut feed, 200, 0, 1, 2);
        assert!(!cpu_resolve(&mut feed, &mut game, true));
        fn high(g: &[u32], b: usize) -> u32 {
            g[16 + 2 * b + 1]
        }
        fn low(g: &[u32], b: usize) -> u32 {
            g[16 + 2 * b]
        }
        // Bits 56..59 the level, 32..55 the count, bits 60..63 as they were; the low dword is never written.
        assert_eq!(high(&game, 7), 0xF000_0000 | 3 << 24 | 64);
        assert_eq!(high(&game, 200), 0xF000_0000 | 1);
        assert_eq!(low(&game, 7), 0xA5A5_0007);
        assert_eq!(low(&game, 200), 0xA5A5_0000 | 200);
        // A bank nobody sampled: 15 and 0 (the game reads 15 as none).
        assert_eq!(high(&game, 0), 0xF000_0000 | 15 << 24);
        assert_eq!(high(&game, 255), 0xF000_0000 | 15 << 24);
        // The header is never written.
        assert!(game[..16].iter().all(|w| *w == 0));
        // The reset: the next packet reports nothing.
        assert_eq!(feed, fresh_feed());
        cpu_resolve(&mut feed, &mut game, true);
        assert_eq!(high(&game, 7), 0xF000_0000 | 15 << 24);
    }

    #[test]
    fn a_count_that_wraps_or_passes_the_games_clamp_is_the_clamp() {
        let mut feed = fresh_feed();
        let mut game = game_words();
        cpu_record(&mut feed, 1, 2, 0x0100_0000, 0); // over 0xFFFFFF in total
        cpu_record(&mut feed, 2, 4, u32::MAX, 3);
        cpu_record(&mut feed, 2, 4, 10, 3); // the slot wraps past 2^32: the overflow bit
        cpu_resolve(&mut feed, &mut game, true);
        assert_eq!(game[17 + 2] & 0xFF_FFFF, lf::COUNT_MAX);
        assert_eq!(game[17 + 4] & 0xFF_FFFF, lf::COUNT_MAX);
        assert_eq!(game[17 + 4] >> 24 & 0xF, 4);
    }

    #[test]
    fn a_reset_only_packet_and_a_device_taint_write_nothing() {
        // CPU taint: write is 0.
        let mut feed = fresh_feed();
        let mut game = game_words();
        let before = game.clone();
        cpu_record(&mut feed, 9, 1, 3, 0);
        assert!(!cpu_resolve(&mut feed, &mut game, false));
        assert_eq!(game, before);
        assert_eq!(feed, fresh_feed());
        // Device taint (the nearest tie): nothing written, the ring is told, the taint cleared with the reset.
        cpu_record(&mut feed, 9, 1, 3, 0);
        feed[lf::FEED_TAINT_AT as usize] = lf::TAINT_NEAREST_TIE;
        assert!(cpu_resolve(&mut feed, &mut game, true));
        assert_eq!(game, before);
        assert_eq!(feed, fresh_feed());
        assert_eq!(ring_name(lf::CODE_LOD_STATS_TAINT), Some(name::NEAREST_TIE));
        assert_eq!(ring_name(42), None);
    }

    fn t(w5: u32, w6: u32, base: u32, last: u32, min_lod: u32) -> Tsharp {
        let mut raw = [0u32; 8];
        raw[3] = base << 12 | last << 16;
        raw[1] = min_lod << 8;
        raw[5] = w5;
        raw[6] = w6;
        let mut t = Tsharp::decode(&raw);
        t.min_lod = min_lod;
        t
    }

    #[test]
    fn the_taint_of_each_bound_t_sharp() {
        let on = 1 << 25;
        let plain = ResForm { handled: true, chain: false, refused: None };
        let chain = ResForm { handled: true, chain: true, refused: None };
        let (yes, no, nofeed) = (StageLod::On, StageLod::Off { offered: false }, StageLod::NoFeed);
        // Not counted: never looked at, whatever the rest says.
        assert_eq!(tsharp_info(&t(0, 5, 3, 0, 0), &ResForm { refused: Some(name::GRADIENT), ..plain }, yes), (0, None));
        // Counted, plainly read: the info word (bank, levels - 1, min lod) and no taint.
        let (info, why) = tsharp_info(&t(on, 0x1_0007, 0, 5, 0x180), &plain, yes);
        assert_eq!((info, why), (lf::info_word(7, 6, 0x180), None));
        assert!(info & rdna::translate::LOD_INFO_ENABLED != 0);
        // BASE_LEVEL, 16 levels, the form no rule counts, the stage without the feedback (named by what the device offers).
        assert_eq!(tsharp_info(&t(on, 1, 2, 5, 0), &plain, yes).1, Some(name::BASE_LEVEL));
        // A nonzero MIN_LOD (an absolute level index, as the view takes it) on a view with BASE_LEVEL other than 0 still refuses by BASE_LEVEL.
        assert_eq!(tsharp_info(&t(on, 1, 2, 5, 0x400), &plain, yes), (0, Some(name::BASE_LEVEL)));
        assert_eq!(tsharp_info(&t(on, 1, 0, 15, 0), &plain, yes).1, Some(name::LEVEL_15));
        assert_eq!(tsharp_info(&t(on, 1, 0, 14, 0), &plain, yes).1, None);
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &ResForm { refused: Some(name::GRADIENT), ..plain }, yes).1, Some(name::GRADIENT));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, StageLod::Off { offered: true }).1, Some(name::FORM_NOT_FIXED));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, no), (0, Some(name::SUBGROUP_NOT_OFFERED)));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, nofeed), (0, Some(name::UNAVAILABLE)));
        // A counted T# no handled form reads (nothing to count) is no taint.
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &ResForm::default(), no).1, None);
        // A fractional view minimum LOD matters to the chain forms only.
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0x80), &chain, yes).1, Some(name::VIEW_MIN_LOD_FRACTION));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0x80), &plain, yes).1, None);
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0x100), &chain, yes).1, None);
        // The stage's standing from its translation, its feedback address and the device's offer.
        assert_eq!(StageLod::of(true, 0x1000, true), yes);
        assert_eq!(StageLod::of(true, 0, true), nofeed);
        assert_eq!(StageLod::of(false, 0x1000, false), no);
        assert_eq!(StageLod::of(false, 0, true), StageLod::Off { offered: true });
    }

    /// `image_sample_<form>` v[4:7], v[0:1], s[<srsrc>], s[8:11] dmask 0xf dim 2D; s_endpgm (as `rdna::translate::lodfeed`'s tests).
    fn program(form: &str) -> Vec<rdna::Inst> {
        let op = rdna::tables::MIMG.iter().find(|(_, x)| x.split('/').next() == Some(form)).unwrap_or_else(|| panic!("{form} is no MIMG op")).0 as u32;
        rdna::decode_program(&[(0x3C << 26) | (op << 18) | (0xF << 8) | (1 << 3), 4 << 8 | 2 << 21, 0xBF81_0000]).unwrap()
    }

    #[test]
    fn a_stage_is_translated_with_the_feedback_only_where_the_code_the_form_and_the_device_agree() {
        let all = offer(&full());
        let (frag, comp) = (program("image_sample"), program("image_sample_l"));
        assert!(stage_wants(&all, true, &frag, Stage::Fragment));
        assert!(stage_wants(&all, true, &comp, Stage::Compute));
        // Not the fixed form (the old store): never.
        assert!(!stage_wants(&all, false, &frag, Stage::Fragment));
        // No handled form: a gradient sample, an implicit one outside a pixel stage, a program with no sample at all.
        assert!(!stage_wants(&all, true, &program("image_sample_d"), Stage::Fragment));
        assert!(!stage_wants(&all, true, &frag, Stage::Compute));
        assert!(!stage_wants(&all, true, &rdna::decode_program(&[0xBF81_0000]).unwrap(), Stage::Fragment));
        // A device that does not offer it for the stage kind (made-up reports).
        let mut no_ballot = full();
        no_ballot.subgroup_ballot = false;
        assert!(!stage_wants(&offer(&no_ballot), true, &frag, Stage::Fragment));
        let mut no_fragment_stores = full();
        no_fragment_stores.fragment_stores = false;
        assert!(!stage_wants(&offer(&no_fragment_stores), true, &frag, Stage::Fragment));
        assert!(stage_wants(&offer(&no_fragment_stores), true, &comp, Stage::Compute));
        assert!(!stage_wants(&lf::LodOffer::default(), true, &frag, Stage::Fragment));
    }

    #[test]
    fn the_forms_of_each_resource_come_from_the_stage_s_own_instructions() {
        let forms = |form: &str, stage: Stage| {
            let code = program(form);
            let plan = rdna::analysis::analyze(&code, 24, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            forms_by_resource(&code, &plan, stage)
        };
        // The image (resource 0) is handled by every counted form; the sampler of a bias or explicit sample carries the chain.
        let f = forms("image_sample", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].chain, f[0].refused), (true, false, None));
        assert!(f.iter().all(|r| !r.chain));
        let f = forms("image_sample_l", Stage::Compute);
        assert_eq!((f[0].handled, f[0].chain, f[0].refused), (true, true, None));
        assert!(f.iter().skip(1).any(|r| r.chain), "the sampler resource");
        let f = forms("image_sample_lz", Stage::Fragment);
        assert!(f[0].chain && f[0].handled);
        // The forms no rule counts name their refusal and are not handled.
        let f = forms("image_sample_d", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].refused), (false, Some(name::GRADIENT)));
        let f = forms("image_sample_c", Stage::Fragment);
        assert_eq!(f[0].refused, Some(name::COMPARE));
        let f = forms("image_gather4", Stage::Fragment);
        assert_eq!(f[0].refused, Some(name::GATHER));
        let f = forms("image_sample", Stage::Compute);
        assert_eq!((f[0].handled, f[0].refused), (false, Some(name::IMPLICIT_OUTSIDE_PIXEL)));
    }

    #[test]
    fn the_push_words_and_the_unchanged_cases() {
        let p = push_words(0x11_2233_4455_6677, 0xAA_BBCC_DDEE_FF00, true, 0x1_0000_0010, 9);
        assert_eq!(p, [0x4455_6677, 0x0011_2233, 0xDDEE_FF00, 0x00AA_BBCC, 1, 0x10, 1, 9]);
        assert_eq!(lf::KERNEL_PC_DWORDS as usize, p.len());
        // The must-change-nothing case: with no counted T# nothing is noted and the interval is clean at the packet.
        let mut iv = Interval::default();
        assert!(iv.is_clean());
        assert!(plan_packet(&mut iv, 0x4_0000_0000, 0x1000, FLAGS_REPORT_AND_RESET).unwrap().unwrap().write);
        // A fresh feed is the kernel's own end state.
        let mut feed = fresh_feed();
        let mut game = game_words();
        cpu_resolve(&mut feed, &mut game, true);
        assert_eq!(feed, fresh_feed());
    }
}
