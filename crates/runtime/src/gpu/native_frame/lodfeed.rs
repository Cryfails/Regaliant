//! LOD statistics feedback, the engine's side (`rdna::translate::lodfeed` is the translator's): what the private LOD_STATS packet
//! (`sceAgcDcbGetLodStats`) answers.
//!
//! * The device offer: whether a stage kind may be translated with the feedback (`DeviceReport`, made once from the device's report by
//!   `offer_modes::lod_stages`; every read goes through the engine's modes, `offer_modes::current().lod_offer()`, never the process's device;
//!   never a card, vendor or driver name). A device that does not offer it gets no feedback in that stage kind, and a counted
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
use super::images::lod_counter;
use super::issue::seam::BufRef;
use crate::gpu::desc::Tsharp;
use ash::vk;
use parking_lot::Mutex;
use rdna::translate::lodfeed as lf;
use rdna::translate::Stage;
use std::collections::HashMap;
use std::sync::OnceLock;

pub use lf::name;

/// The packet's flags (PAL `PM4_ME_GET_LOD_STATS`: interval bits 2..9, reset_cnt 10..17, reset_force 18, report_and_reset 19, cache_policy
/// 28..29): the bit the game sends is report and reset ([`FLAGS_REPORT_AND_RESET`]); the cache policy is a hint (the bytes written are the
/// same). The other fields are read as their PAL names say ([`PacketFlags::mode`], an estimate).
pub const FLAGS_REPORT_AND_RESET: u32 = 1 << 19;
pub const FLAGS_CACHE_POLICY: u32 = 3 << 28;

/// The packet's own names (the packet, not a sample or a T#): what the reader and the queue name when a packet is not the one the source
/// describes.
pub mod packet_name {
    /// The packet's argument count is not the library's four (`hle/libs/agc_cmd.rs` `sceAgcDcbGetLodStats` writes buffer lo, hi, size,
    /// flags): another count would read the next packet's words as flags.
    pub const LENGTH: &str = "lod_stats_packet_length";
    /// PAL defines `GET_LOD_STATS` only in `gfx9_plus_merged_f32_me_pm4_packets.h` (the ME, the graphics engine, `PM4_ME_GET_LOD_STATS`); the
    /// compute engine's (MEC) packet header has no such packet, and the library call is a Dcb (draw command buffer) call. A queue that is not
    /// the graphics queue does not get the answer.
    pub const NOT_GRAPHICS_QUEUE: &str = "lod_stats_not_graphics_queue";
    /// An earlier packet of the game was refused after the game asked for its report: the feedback buffer was not reset by it, so the counts
    /// the next packet holds span more than one interval.
    pub const AFTER_REFUSED: &str = "lod_stats_after_refused_packet";
}

/// The packet's flags dword as PAL names its fields (`PM4_ME_GET_LOD_STATS` ordinal 5: interval bits 2..9, reset_cnt 10..17, reset_force
/// 18, report_and_reset 19, cache_policy 28..29; the rest reserved) and as the library packs them (`hle/libs/agc_cmd.rs` `sceAgcDcbGetLodStats`:
/// `(cache_policy & 3) << 28 | (report_and_reset & 1) << 19 | (reset_force & 1) << 18 | (reset_cnt & 0xFF) << 10 | (interval & 0xFF) << 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketFlags {
    pub interval: u32,
    pub reset_cnt: u32,
    pub reset_force: bool,
    pub report_and_reset: bool,
    pub cache_policy: u32,
    /// The bits PAL leaves reserved (0..1, 20..27, 30..31).
    pub reserved: u32,
}

impl PacketFlags {
    pub fn decode(flags: u32) -> PacketFlags {
        const USED: u32 = 0xFF << 2 | 0xFF << 10 | 1 << 18 | 1 << 19 | 3 << 28;
        PacketFlags {
            interval: flags >> 2 & 0xFF,
            reset_cnt: flags >> 10 & 0xFF,
            reset_force: flags >> 18 & 1 != 0,
            report_and_reset: flags >> 19 & 1 != 0,
            cache_policy: flags >> 28 & 3,
            reserved: flags & !USED,
        }
    }

    /// What the packet does, from the fields' PAL names (PAL gives names and bit positions only, so this is an estimate wherever the game sends
    /// more than report and reset; [`estimate::FLAGS`](lf::estimate::FLAGS) is labelled then):
    ///
    /// * `report_and_reset` set: report (the entries are written) and reset (the counters are cleared): what the game sends;
    /// * `report_and_reset` clear and neither `reset_force` nor `reset_cnt`: a report without a reset (the entries are written, the counters
    ///   kept);
    /// * `report_and_reset` clear and `reset_force` or a `reset_cnt`: a reset alone (nothing is written, the counters are cleared);
    /// * `interval` is ignored (the engine samples at each packet: there is no hardware sampling period to wait for), and so is the cache
    ///   policy;
    /// * a reserved bit (PAL leaves bits 0..1, 20..27 and 30..31 reserved) has no meaning in any source: the named refusal [`name::FLAGS`].
    pub fn mode(&self) -> Result<PacketMode, &'static str> {
        if self.reserved != 0 {
            return Err(name::FLAGS);
        }
        let reset_asked = self.reset_force || self.reset_cnt != 0;
        let report = self.report_and_reset || !reset_asked;
        let reset = self.report_and_reset || reset_asked;
        let exact = self.report_and_reset && !self.reset_force && self.reset_cnt == 0 && self.interval == 0;
        Ok(PacketMode { report, reset, labels: if exact { 0 } else { lf::estimate::FLAGS } })
    }
}

/// What a packet does with the counters (`PacketFlags::mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketMode {
    /// The game's entries are written from the counters.
    pub report: bool,
    /// The counters are cleared after the report (or alone).
    pub reset: bool,
    /// The estimate labels of this reading (`lf::estimate`).
    pub labels: u16,
}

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

/// The offer of the LOD feedback every translation takes (owner G372): what the engine's modes say for each stage kind
/// (`offer_modes::Modes::lod_offer`, from the device's report once at device creation, and in the store key through the modes' digest).
/// Nothing here asks the process's Vulkan context: a stage's translation, a draw's data, a dispatch's feed and the store tool all read this one
/// value, so a program has one translation per offer. Before a device exists the modes are those of no device: nothing is offered.
/// Cost: one `OnceLock` read and a few bool copies; called once per stage decode, per draw stage and per dispatch of a program stored with
/// the feedback, never per command.
pub fn device_offer() -> lf::LodOffer {
    crate::gpu::offer_modes::current().lod_offer()
}

/// Whether these modes offer the feedback to a compute stage: the dispatch-time read (`CsGpu::lod_feed`), the offer the stored program was
/// lowered under (`direct::store::compute::lower_with`) from the same modes. One bool test.
pub fn compute_offered(modes: &crate::gpu::offer_modes::Modes) -> bool {
    modes.lod_offer().of(Stage::Compute)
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
/// [`name`] (or [`packet_name`]). Few and distinct: a cap keeps a pathological frame from growing it.
///
/// An entry made by the graphics queue's own stream (a draw, or a dispatch of the graphics queue) is in the packet's stream order and is
/// taken by the next packet. An entry of work on another queue (`at`: its slot and the batch value the work completes at) is not ordered
/// against the packet but by the game's own waits: the packet takes it only when that work is complete at the time the packet is recorded,
/// and keeps it otherwise (work not complete then may run on either side of the packet's kernel).
#[derive(Debug, Default)]
pub struct Interval {
    taints: Vec<(&'static str, Option<(usize, u64)>)>,
}

/// The most distinct entries one interval keeps.
const TAINT_CAP: usize = 32;

impl Interval {
    /// A taint of the graphics stream (in the packet's order).
    pub fn note(&mut self, why: &'static str) {
        self.note_at(why, None);
    }

    /// A taint of work on `at` = (queue slot, batch value it completes at); None: in the stream of the packet.
    pub fn note_at(&mut self, why: &'static str, at: Option<(usize, u64)>) {
        if let Some(e) = self.taints.iter_mut().find(|e| e.0 == why && e.1.map(|a| a.0) == at.map(|a| a.0)) {
            // The same name from the same queue: the newest batch decides when it may be taken.
            if let (Some(old), Some(new)) = (e.1.as_mut(), at) {
                old.1 = old.1.max(new.1);
            }
            return;
        }
        if self.taints.len() < TAINT_CAP {
            self.taints.push((why, at));
        }
    }

    /// What the packet of queue `slot` takes: the stream's entries and the entries of `slot` itself, and the entries of another queue whose
    /// work is done (`done(slot)` is that queue's newest completed batch value). The names are distinct, in the order they were noted. An
    /// entry of another queue that is not done stays, and taints this packet too.
    pub fn take_for(&mut self, slot: usize, done: &dyn Fn(usize) -> u64) -> Vec<&'static str> {
        let mut out: Vec<&'static str> = Vec::new();
        let mut keep = Vec::new();
        for e in std::mem::take(&mut self.taints) {
            if !out.contains(&e.0) {
                out.push(e.0);
            }
            match e.1 {
                Some((q, batch)) if q != slot && done(q) < batch => keep.push(e),
                _ => {}
            }
        }
        self.taints = keep;
        out
    }

    /// What a packet that does not reset (a report that keeps the counters) sees of the interval: the same names [`Interval::take_for`] would
    /// take, and the interval stays as it is (the counters it describes were not cleared).
    pub fn peek_for(&mut self, slot: usize, done: &dyn Fn(usize) -> u64) -> Vec<&'static str> {
        let saved = self.taints.clone();
        let names = self.take_for(slot, done);
        self.taints = saved;
        names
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

/// Notes a taint of work on another queue (its slot and the batch value it completes at).
pub fn taint_at(why: &'static str, at: Option<(usize, u64)>) {
    INTERVAL.lock().note_at(why, at);
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The packet
// ---------------------------------------------------------------------------------------------------------------------------------

/// What one packet does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PacketPlan {
    /// The game's buffer.
    pub game: u64,
    /// The kernel writes the game's entries (the packet reports and the interval is clean on the CPU).
    pub write: bool,
    /// The kernel clears the feedback buffer after the report (or alone). A report without a reset keeps it.
    pub reset: bool,
    /// The taints of the interval, in the order they were noted.
    pub taints: Vec<&'static str>,
    /// The estimate labels of the packet's flags (`PacketMode::labels`).
    pub labels: u16,
}

impl PacketPlan {
    /// The kernel's mode word (`lf::MODE_WRITE`, `lf::MODE_KEEP`).
    pub fn mode_word(&self) -> u32 {
        (if self.write { lf::MODE_WRITE } else { 0 }) | (if self.reset { 0 } else { lf::MODE_KEEP })
    }

    /// Whether the kernel has anything to do (a report that cannot be written and does not reset leaves the buffer and the game's bytes as they are).
    pub fn runs(&self) -> bool {
        self.write || self.reset
    }
}

/// The packet's decision (PAL `PM4_ME_GET_LOD_STATS`, the game's own reader eboot 0xac91ff, 0xac9209): `Ok(None)` for no buffer; a named
/// skip for a reserved flag bit, alignment or size no source gives a meaning; else the plan, taking the interval's taints (see
/// [`Interval::take_for`]; a packet that does not reset only looks at them, [`Interval::peek_for`]). A skipped packet (a buffer, and no
/// answer) did not reset the feedback buffer, so it notes [`packet_name::AFTER_REFUSED`] into the interval: the next packet's counts span
/// both and it resets only.
pub fn plan_packet(iv: &mut Interval, addr: u64, size: u32, flags: u32, slot: usize, done: &dyn Fn(usize) -> u64) -> Result<Option<PacketPlan>, &'static str> {
    if addr == 0 {
        return Ok(None);
    }
    let refuse = |iv: &mut Interval, why: &'static str| {
        iv.note(packet_name::AFTER_REFUSED);
        Err(why)
    };
    let mode = match PacketFlags::decode(flags & !FLAGS_CACHE_POLICY).mode() {
        Ok(m) => m,
        Err(why) => return refuse(iv, why),
    };
    // PAL: base_lo holds address bits 6..31, so bits 0..5 are not part of it.
    if addr & 0x3F != 0 {
        return refuse(iv, name::BUFFER_UNALIGNED);
    }
    if u64::from(size) < lf::GAME_BYTES {
        return refuse(iv, name::BUFFER_TOO_SMALL);
    }
    let taints = if mode.reset { iv.take_for(slot, done) } else { iv.peek_for(slot, done) };
    Ok(Some(PacketPlan { game: addr, write: mode.report && taints.is_empty(), reset: mode.reset, taints, labels: mode.labels }))
}

/// The process's packet decision, for the packet of queue `slot` (`done`: a queue's newest completed batch value).
pub fn plan_process_packet(addr: u64, size: u32, flags: u32, slot: usize, done: &dyn Fn(usize) -> u64) -> Result<Option<PacketPlan>, &'static str> {
    let plan = plan_packet(&mut INTERVAL.lock(), addr, size, flags, slot, done)?;
    if let Some(p) = &plan {
        estimate(p.labels);
    }
    Ok(plan)
}

/// A packet the sink could not answer after it was planned (no kernel, no placement): its interval was taken but the feedback buffer was not
/// reset, so the next packet spans both ([`packet_name::AFTER_REFUSED`]).
pub fn packet_refused() {
    taint(packet_name::AFTER_REFUSED);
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

/// The kernel's push constants for a packet (`lf::KERNEL_PC_DWORDS`): game address, feed address, mode (`PacketPlan::mode_word`), refusal ring
/// address, detail.
pub fn push_words(game: u64, feed: u64, mode: u32, ring: u64, detail: u32) -> [u32; lf::KERNEL_PC_DWORDS as usize] {
    [game as u32, (game >> 32) as u32, feed as u32, (feed >> 32) as u32, mode, ring as u32, (ring >> 32) as u32, detail]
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
    let pc: Vec<u8> = push_words(base + dst.offset, feed.address, plan.mode_word(), ring, detail).iter().flat_map(|w| w.to_le_bytes()).collect();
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
/// (`lf::TAINT_DEVICE`; no sample form sets one now: a nearest tie is an estimate, `lf::estimate::NEAREST_TIE`).
pub fn ring_name(code: u32) -> Option<&'static str> {
    (code == lf::CODE_LOD_STATS_TAINT).then_some(name::DEVICE_TAINT)
}

// ---------------------------------------------------------------------------------------------------------------------------------
// What a draw or dispatch writes for the stage's images and samplers
// ---------------------------------------------------------------------------------------------------------------------------------

/// What a stage's code does with one image resource, for the feedback (from its sampling instructions, `lf::lod_use`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResForm {
    /// Some instruction that counts reads it (the feedback counts it when the stage is translated with it).
    pub handled: bool,
    /// Some form reads it by the Vulkan chain (bias, explicit LOD, lz, gradient): the view's minimum LOD is read as a float, and the sampler's
    /// words are part of the data.
    pub chain: bool,
    /// The estimate labels of the forms that read it (`lf::estimate`): what the census names where a counted T# is read by them.
    pub labels: u16,
}

/// Each plan resource's forms, by its index (an empty list for a program with no image resource). An image resource gets what the
/// instructions that read it do; a sampler resource, `chain` when a form that reads the sampler's LOD values (bias, explicit LOD, lz, gradient)
/// uses it.
pub fn forms_by_resource(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, stage: Stage) -> Vec<ResForm> {
    let mut out = vec![ResForm::default(); plan.resources.len()];
    for i in insts {
        let Some(name) = i.name() else { continue };
        let Some(&(r, smp)) = plan.inst_res.get(&i.pc) else { continue };
        // MIMG DIM 6 and 7: the multisampled 2D types (`translate::dims_of_mimg`).
        let msaa = i.mimg_dim() >= 6;
        let u = lf::lod_use(name, stage, msaa);
        if u.form == lf::LodForm::NotImage {
            continue;
        }
        if let Some(slot) = out.get_mut(r) {
            slot.handled |= u.form.handled();
            slot.chain |= u.form.chain();
            slot.labels |= u.labels;
        }
        if let (true, Some(s)) = (u.form.chain(), smp) {
            if let Some(slot) = out.get_mut(s) {
                slot.chain = true;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The census of estimates
// ---------------------------------------------------------------------------------------------------------------------------------

/// How often each estimate label was taken (`lf::estimate`): one counter per label, a relaxed add each. The census name of a label is
/// `lod_stats_estimate:<form>`; the first time a label is taken the engine logs it once. Cost: nothing for a draw or dispatch that binds no
/// counted T# a labelled form reads; else one relaxed add for each label of each such T#.
pub struct Census {
    counts: [std::sync::atomic::AtomicU64; 14],
}

impl Census {
    pub const fn new() -> Census {
        Census { counts: [const { std::sync::atomic::AtomicU64::new(0) }; 14] }
    }

    /// Takes the labels in `mask`. Returns the labels that were taken for the first time (to log).
    pub fn note(&self, mask: u16) -> u16 {
        let mut first = 0;
        for (k, (bit, _)) in lf::estimate::ALL.iter().enumerate() {
            if mask & bit != 0 && self.counts[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                first |= bit;
            }
        }
        first
    }

    /// The census: (name, count) for each label taken.
    pub fn lines(&self) -> Vec<(&'static str, u64)> {
        lf::estimate::ALL.iter().enumerate().map(|(k, (_, n))| (*n, self.counts[k].load(std::sync::atomic::Ordering::Relaxed))).filter(|(_, c)| *c != 0).collect()
    }
}

impl Default for Census {
    fn default() -> Census {
        Census::new()
    }
}

static CENSUS: Census = Census::new();

/// Takes the estimate labels in `mask` into the process's census (logged once for each label the first time).
pub fn estimate(mask: u16) {
    if mask == 0 {
        return;
    }
    for n in lf::estimate::names(CENSUS.note(mask)) {
        crate::info!("native_frame: LOD feedback is an estimate here: {n}");
    }
}

/// The process's census of estimates (`lod_stats_estimate:<form>`, count).
pub fn estimate_census() -> Vec<(&'static str, u64)> {
    CENSUS.lines()
}

/// The estimate labels a counted T# read by `form` brings: the form's own labels, the base level (the count is absolute: the view's BASE_LEVEL is
/// added), and the view's minimum LOD fraction taken as the float where a chain form reads it (Vulkan "Image Level(s) Selection": the device
/// may take the float or its integer). Not counted, or read by no form: none.
pub fn tsharp_labels(t: &Tsharp, form: &ResForm) -> u16 {
    if lod_counter(&t.raw).is_none() || (!form.handled && form.labels == 0) {
        return 0;
    }
    let mut labels = form.labels;
    // A multisampled T# holds its sample count in LAST_LEVEL and base level 0 (RDNA2 ISA Table 45): no base level to add.
    if form.handled && view_of(t).0 != 0 {
        labels |= lf::estimate::BASE_LEVEL;
    }
    if form.handled && form.chain && t.min_lod & 0xFF != 0 {
        labels |= lf::estimate::VIEW_MIN_LOD_FRACTION;
    }
    labels
}

/// The view a counted T# gives the feedback: (base level, last level). RDNA2 ISA Table 45: base level "largest mip level in the resource view.
/// For MSAA, this should be set to 0" and last level "smallest mip level in resource view. For MSAA, holds log2(number of samples)": a
/// multisampled T# (types 14 and 15) is one level at 0.
pub fn view_of(t: &Tsharp) -> (u32, u32) {
    if t.ty >= 14 { (0, 0) } else { (t.base_level, t.last_level) }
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
/// * a counted view whose last level is 15 (absolute): `LEVEL_15` (the game reads 15 as none);
/// * read by a form that counts in a stage without the feedback: the device's `SUBGROUP_NOT_OFFERED` when it does not offer it, else
///   `FORM_NOT_FIXED` (and `UNAVAILABLE` where the stage has it but the engine made no buffer).
///
/// The info word carries the view's base level, so a counted view with BASE_LEVEL other than 0 counts the absolute level (an estimate,
/// [`tsharp_labels`]); a fractional view minimum LOD is read as the float. Neither is a taint.
pub fn tsharp_info(t: &Tsharp, form: &ResForm, stage: StageLod) -> (u32, Option<&'static str>) {
    let Some(bank) = lod_counter(&t.raw) else { return (0, None) };
    let (base, last) = view_of(t);
    // The counted level is absolute (base included): it must fit the game's field, which reads 15 as none.
    if last > lf::MAX_LEVEL {
        return (0, Some(name::LEVEL_15));
    }
    let levels = last.saturating_sub(base) + 1;
    let info = lf::info_word(u32::from(bank), base, levels, t.min_lod.min(0xFFF));
    if form.handled && stage != StageLod::On {
        return (0, Some(match stage {
            StageLod::NoFeed => name::UNAVAILABLE,
            StageLod::Off { offered: true } => name::FORM_NOT_FIXED,
            _ => name::SUBGROUP_NOT_OFFERED,
        }));
    }
    (info, None)
}

/// A counted T# bound to a dispatch of a program stored without the feedback (the base set `direct::store::compute::native_spec`; `lower_with` adds the
/// feedback where the code and the device have it, `compute_image_info`): what such a dispatch samples is not counted. Named (`FORM_NOT_FIXED`),
/// never counted as nothing: the interval is tainted.
/// `at`: the dispatch's queue slot and the batch value it completes at when it is not in the packet's own stream order (`CsGpu::lod_point`).
pub fn taint_compute_image(t: &Tsharp, at: Option<(usize, u64)>) {
    if lod_counter(&t.raw).is_some() {
        taint_at(name::FORM_NOT_FIXED, at);
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------
// A compute dispatch
// ---------------------------------------------------------------------------------------------------------------------------------

/// How a compute dispatch stands to the feedback: the stored program was translated with it (`Spec::lod_stats`, from the code and the device
/// offer when the store was made, `lower_with`), the device offers it to a compute stage now, the feedback buffer's address (0: none), and
/// whether the dispatch is on the graphics queue (the queue of the LOD_STATS packet: PAL defines the packet only for the graphics engine).
///
/// Per dispatch: nothing for a program stored without the feedback. With it: the address (two dwords of the SGPR block), one info word for
/// each counted T# a handled form reads, and the sampler words of each S# a chain form reads. Per sample in the shader: as a pixel stage's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeLod {
    pub translated: bool,
    pub stage: StageLod,
    pub gfx: bool,
}

impl ComputeLod {
    /// `translated`: the stored program carries the feedback; `feed`: the feedback buffer's address; `offered`: the device offers it to a
    /// compute stage (`offer_modes::current().lod_offer().of(Stage::Compute)`); `gfx`: the dispatch is of the graphics queue.
    pub fn of(translated: bool, feed: u64, offered: bool, gfx: bool) -> ComputeLod {
        let stage = if !translated || !offered { StageLod::Off { offered } } else { StageLod::of(true, feed, true) };
        ComputeLod { translated, stage, gfx }
    }

    /// The feedback buffer's address the dispatch's SGPR block holds (0: the translated sample counts nothing).
    pub fn feed(&self, feed: u64) -> u64 {
        if self.stage == StageLod::On { feed } else { 0 }
    }

    /// Dwords the SGPR block has beyond the fixed layout's for the feedback address: the dword after the stage's clip control or presence
    /// word (a compute stage has none) and the address's two dwords (`lf`'s `lod_feed_offset`).
    pub fn block_extra(&self) -> usize {
        if self.translated { 2 } else { 0 }
    }
}

/// Writes the feedback buffer's address into a compute dispatch's SGPR block (`rdna::translate::lod_feed_offset`: the same place a pixel or
/// vertex stage has it). The block must hold [`ComputeLod::block_extra`] more dwords than the fixed layout.
pub fn put_compute_feed(block: &mut [u32], plan: &rdna::analysis::Plan, feed: u64) {
    let at = rdna::translate::lod_feed_offset(plan) as usize;
    block[at] = feed as u32;
    block[at + 1] = (feed >> 32) as u32;
}

/// What a counted T# bound to a dispatch gives the dispatch's block: its info word (0: not counted by this dispatch's shader), and the taint noted
/// through `note` for the interval the next LOD_STATS packet reports.
///
/// * a program stored without the feedback: [`name::FORM_NOT_FIXED`] for every counted T# (as before: what it samples is not counted);
/// * a program with it: [`tsharp_info`], the rule a draw's stage has (16 levels is named; a form that counts is counted, its info word is the
///   result, and the estimate labels it brings go to the census, [`tsharp_labels`]);
/// * the dispatch is on a queue that is not the graphics queue: [`name::OTHER_QUEUE`] too (no source orders it against the packet).
///
/// A T# that does not count (word 5 bit 25 clear) costs one bit test.
pub fn compute_image_info(t: &Tsharp, form: &ResForm, lod: &ComputeLod, note: &mut dyn FnMut(&'static str)) -> u32 {
    if lod_counter(&t.raw).is_none() {
        return 0;
    }
    if !lod.translated {
        note(name::FORM_NOT_FIXED);
        return 0;
    }
    let (info, why) = tsharp_info(t, form, lod.stage);
    if let Some(why) = why {
        note(why);
    } else if form.handled && !lod.gfx {
        note(name::OTHER_QUEUE);
    }
    if lod.stage == StageLod::On {
        estimate(tsharp_labels(t, form));
    }
    if form.handled && lod.stage == StageLod::On { info } else { 0 }
}

/// The entry `k` of an image table of a dispatch: its info word to put at `lod_info_offset + IMAGE_TABLE_LEN * table_slot + k` (Some, the first
/// `IMAGE_TABLE_LEN` entries), or the taint of an entry past them (a counted one has no info word of its own: [`name::TABLE_OVERFLOW`]).
pub fn compute_table_entry(t: &Tsharp, k: usize, form: &ResForm, lod: &ComputeLod, note: &mut dyn FnMut(&'static str)) -> Option<u32> {
    if k < rdna::translate::IMAGE_TABLE_LEN as usize {
        return Some(compute_image_info(t, form, lod, note));
    }
    if lod_counter(&t.raw).is_some() {
        note(if lod.translated { name::TABLE_OVERFLOW } else { name::FORM_NOT_FIXED });
    }
    None
}

/// The sampler info of an S# a dispatch's chain form reads (`sampler_words`), for the info block of its sampler resource: only a program with the
/// feedback that the device runs with its buffer asks for it (one hash lookup of a distinct S#, kept).
pub fn compute_sampler_info(s: &[u32; 4], form: &ResForm, lod: &ComputeLod) -> Option<[u32; 4]> {
    if lod.stage != StageLod::On || !form.chain {
        return None;
    }
    let w = sampler_words(s)?;
    estimate(sampler_labels(&w));
    Some(w)
}

/// The estimate labels of a sampler's info words (`lf::sampler_info`) read by a chain form: a NEAREST mipmap mode has levels whose fraction is
/// exactly one half, where Vulkan leaves `nearest()` to the device and the estimate takes `floor(d + 0.5)` ([`lf::estimate::NEAREST_TIE`]).
/// Noted where the stage reads such a sampler through a chain form with the feedback on.
pub fn sampler_labels(w: &[u32; 4]) -> u16 {
    if w[3] >> 31 != 0 { lf::estimate::NEAREST_TIE } else { 0 }
}

/// An image or a sampler the device resolves (a shader of the frame wrote its T# or S#): whether it counts, and with what sampler, is not known
/// on the CPU. Named for a program with the feedback when a form that counts or is labelled reads it (as `put_lod_stage` does for a draw); a
/// program without it keeps what it had (nothing).
pub fn compute_gpu_resolved(sampler: bool, form: &ResForm, lod: &ComputeLod, note: &mut dyn FnMut(&'static str)) {
    if !lod.translated {
        return;
    }
    if sampler {
        if form.chain {
            note(name::SSHARP_GPU_RESOLVED);
        }
    } else if form.handled || form.labels != 0 {
        note(if matches!(lod.stage, StageLod::Off { .. }) { name::SUBGROUP_NOT_OFFERED } else { name::TSHARP_GPU_RESOLVED });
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
    cpu_mode(feed, game, u32::from(write))
}

/// [`cpu_resolve`] for a kernel mode word (`lf::MODE_WRITE`, `lf::MODE_KEEP`): with `MODE_KEEP` the feedback buffer is left as it was.
#[cfg(test)]
pub fn cpu_mode(feed: &mut [u32], game: &mut [u32], mode: u32) -> bool {
    let write = mode & lf::MODE_WRITE != 0;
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
    if mode & lf::MODE_KEEP == 0 {
        feed.copy_from_slice(&fresh_feed());
    }
    named
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packet of the graphics queue (slot 0) with every other queue's work done.
    fn plan_packet(iv: &mut Interval, addr: u64, size: u32, flags: u32) -> Result<Option<PacketPlan>, &'static str> {
        super::plan_packet(iv, addr, size, flags, 0, &|_| u64::MAX)
    }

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

    /// Row fl3lodcs3 (the draw stages' data and the dispatch's offer): the draw stage's offer (`device_offer`) and the dispatch's
    /// (`compute_offered`) are the offer the modes hold, for each stage kind: two made-up reports (everything, nothing) and the modes of no
    /// device give the matching answer. A test process has no device, so the process's offer is that of no device (nothing offered), as before.
    #[test]
    fn the_draw_and_dispatch_offers_are_the_offer_of_the_modes_for_each_stage_kind() {
        use crate::gpu::offer::{Offer, Report};
        use crate::gpu::offer_modes::{current, known, lod_stages, modes, Modes};
        use crate::gpu::spirv_code::FloatFacts;
        let kinds = [Stage::Vertex, Stage::Fragment, Stage::Compute];
        let (on, off) = (modes(&Offer::from_report(Report::everything()), &FloatFacts::NONE), modes(&Offer::from_report(Report::nothing()), &FloatFacts::NONE));
        for (m, want) in [(&on, [true; 3]), (&off, [false; 3]), (&Modes::NONE, [false; 3])] {
            assert_eq!(kinds.map(|k| m.lod_offer().of(k)), want);
            assert_eq!(compute_offered(m), want[2]);
        }
        // Only the compute bit of the modes decides the dispatch's offer; the stage kinds of a draw their own.
        for bits in 0..8u32 {
            let lod = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let m = Modes { lod, ..on };
            assert_eq!(compute_offered(&m), lod[2], "{bits}");
            assert_eq!(kinds.map(|k| m.lod_offer().of(k)), lod, "{bits}");
        }
        // The modes are made from the report by `lod_stages` and nothing else.
        assert_eq!(on.lod, lod_stages(&Report::everything()));
        assert_eq!(off.lod, lod_stages(&Report::nothing()));
        // The process's offer is the modes' (before a device exists, those of no device).
        assert_eq!(device_offer(), current().lod_offer());
        assert_eq!(compute_offered(current()), device_offer().of(Stage::Compute));
        if !known() {
            assert_eq!(device_offer().stages(), [false; 3]);
        }
    }

    /// Row fl3lodcs3: no LOD offer read asks the process's device. `device_offer` is the modes' value and `device_report` is gone; the dispatch's
    /// default `lod_feed` and the draw stages' data take the offer through it; the rest of the engine reads no `DeviceFacts` LOD field.
    #[test]
    fn no_lod_offer_read_asks_the_process_device() {
        let strip = |src: &str, until: &str| -> String {
            src.split(until).next().unwrap().lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n")
        };
        let feed = strip(include_str!("lodfeed.rs"), "mod tests {");
        assert!(!feed.contains("fn device_report"), "the process's device report is not read for the offer");
        assert!(!feed.contains("get_physical_device_features") && !feed.contains("get_physical_device_properties2"), "no device query here");
        let offer_fn = feed.split("pub fn device_offer()").nth(1).unwrap().split("\n}").next().unwrap();
        assert!(offer_fn.contains("offer_modes::current().lod_offer()"), "{offer_fn}");
        assert!(!offer_fn.contains("ctx") && !offer_fn.contains("OnceLock"), "{offer_fn}");
        let compute = strip(include_str!("compute.rs"), "mod tests {");
        let default_lod_feed = compute.split("fn lod_feed(&self)").nth(1).unwrap().split("\n    }").next().unwrap();
        assert!(default_lod_feed.contains("compute_offered(crate::gpu::offer_modes::current())"), "{default_lod_feed}");
        assert!(!default_lod_feed.contains("device_offer") && !default_lod_feed.contains("ctx"), "{default_lod_feed}");
        let draw = strip(include_str!("draw.rs"), "mod tests;");
        assert!(draw.contains("lod::device_offer().of(kind)"), "the draw stages' data read the offer through the modes' value");
    }

    #[test]
    fn the_packet_flags_table() {
        let game = 0x4_0000_0000u64;
        let ok = |flags: u32| plan_packet(&mut Interval::default(), game, 0x1000, flags);
        // Report and reset with any cache policy: what the game sends, written and reset, no estimate.
        for policy in 0..4u32 {
            let p = ok(FLAGS_REPORT_AND_RESET | policy << 28).expect("handled").expect("a plan");
            assert_eq!((p.game, p.write, p.reset, p.taints.len(), p.labels), (game, true, true, 0, 0), "policy {policy}");
            assert_eq!(p.mode_word(), lf::MODE_WRITE);
        }
        // The interval (bits 2..9) is ignored, the reset count (10..17) and the force bit (18) next to the report bit are redundant: still a
        // report and reset, and the estimate is labelled (the engine took a reading PAL gives no semantics for).
        for bit in 2..=18 {
            let p = ok(FLAGS_REPORT_AND_RESET | 1 << bit).unwrap().unwrap();
            assert_eq!((p.write, p.reset, p.labels), (true, true, lf::estimate::FLAGS), "bit {bit}");
        }
        // The report bit clear: a report that keeps the counters (the engine writes and does not reset) ...
        let p = ok(0).unwrap().unwrap();
        assert_eq!((p.write, p.reset, p.labels, p.mode_word(), p.runs()), (true, false, lf::estimate::FLAGS, lf::MODE_WRITE | lf::MODE_KEEP, true));
        let p = ok(1 << 5).unwrap().unwrap();
        assert_eq!((p.write, p.reset), (true, false), "the interval alone changes neither");
        // ... or, with the force bit or a reset count, a reset alone (nothing written, the counters cleared).
        for flags in [1u32 << 18, 1 << 10, 0xFF << 10, 1 << 17, 1 << 18 | 7 << 10 | 3 << 2] {
            let p = ok(flags).unwrap().unwrap();
            assert_eq!((p.write, p.reset, p.mode_word(), p.labels), (false, true, 0, lf::estimate::FLAGS), "{flags:#x}");
        }
        // Reserved bits (PAL: 0..1, 20..27, 30..31) have no meaning in any source: named, with or without the report bit.
        for bit in [0, 1, 20, 21, 27, 30, 31] {
            assert_eq!(ok(FLAGS_REPORT_AND_RESET | 1 << bit), Err(name::FLAGS), "bit {bit}");
            assert_eq!(ok(1 << bit), Err(name::FLAGS), "bit {bit}");
        }
        // No buffer: nothing, and no flag is looked at.
        assert_eq!(plan_packet(&mut Interval::default(), 0, 0, 1), Ok(None));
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
        iv.note(name::TABLE_OVERFLOW);
        iv.note(name::TABLE_OVERFLOW);
        iv.note(name::LEVEL_15);
        // A skipped packet (a reserved bit) leaves the taints (and adds its own: the feedback buffer was not reset).
        assert_eq!(plan_packet(&mut iv, 0x4_0000_0000, 0x1000, 1), Err(name::FLAGS));
        assert!(!iv.is_clean());
        let p = plan_packet(&mut iv, 0x4_0000_0000, 0x1000, FLAGS_REPORT_AND_RESET).unwrap().unwrap();
        assert!(!p.write && p.reset && p.runs());
        assert_eq!(p.taints, vec![name::TABLE_OVERFLOW, name::LEVEL_15, packet_name::AFTER_REFUSED]);
        // The packet took them: the next interval is clean.
        assert!(iv.is_clean());
        assert!(plan_packet(&mut iv, 0x4_0000_0000, 0x1000, FLAGS_REPORT_AND_RESET).unwrap().unwrap().write);
    }

    #[test]
    fn a_report_that_keeps_the_counters_keeps_the_interval_too() {
        let mut iv = Interval::default();
        iv.note(name::LEVEL_15);
        // A report without a reset over a tainted interval: nothing is written (the counts are not exact), nothing is reset, the taint stays.
        let p = plan_packet(&mut iv, 0x4_0000_0000, 0x1000, 0).unwrap().unwrap();
        assert_eq!((p.write, p.reset, p.runs(), p.taints.clone()), (false, false, false, vec![name::LEVEL_15]));
        assert!(!iv.is_clean(), "the counters were not reset, so the interval still holds its taint");
        // A reset alone takes it.
        let p = plan_packet(&mut iv, 0x4_0000_0000, 0x1000, 1 << 18).unwrap().unwrap();
        assert_eq!((p.write, p.reset, p.taints), (false, true, vec![name::LEVEL_15]));
        assert!(iv.is_clean());
        // A clean interval: the report is written and the counters kept.
        let p = plan_packet(&mut iv, 0x4_0000_0000, 0x1000, 0).unwrap().unwrap();
        assert_eq!((p.write, p.reset, p.runs()), (true, false, true));
        assert!(iv.is_clean());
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
        // Device taint (no sample form sets it now): nothing written, the ring is told, the taint cleared with the reset.
        cpu_record(&mut feed, 9, 1, 3, 0);
        feed[lf::FEED_TAINT_AT as usize] = lf::TAINT_DEVICE;
        assert!(cpu_resolve(&mut feed, &mut game, true));
        assert_eq!(game, before);
        assert_eq!(feed, fresh_feed());
        assert_eq!(ring_name(lf::CODE_LOD_STATS_TAINT), Some(name::DEVICE_TAINT));
        assert_eq!(ring_name(42), None);
    }

    /// A report that keeps the counters (the kernel's keep mode) writes the entries and leaves the feedback buffer as it was; a second report writes
    /// the totals so far; a reset alone then clears. The CPU mirror of the kernel's arithmetic.
    #[test]
    fn a_report_without_a_reset_copies_and_keeps_and_a_reset_alone_clears() {
        let mut feed = fresh_feed();
        let mut game = game_words();
        cpu_record(&mut feed, 4, 6, 10, 0);
        let counted = feed.clone();
        assert!(!cpu_mode(&mut feed, &mut game, lf::MODE_WRITE | lf::MODE_KEEP));
        assert_eq!(game[16 + 2 * 4 + 1], 0xF000_0000 | 6 << 24 | 10, "copied");
        assert_eq!(feed, counted, "kept");
        // More samples, a second report: the totals so far.
        cpu_record(&mut feed, 4, 2, 5, 1);
        cpu_mode(&mut feed, &mut game, lf::MODE_WRITE | lf::MODE_KEEP);
        assert_eq!(game[16 + 2 * 4 + 1], 0xF000_0000 | 2 << 24 | 15);
        // A reset alone: the game's bytes as they were, the counters cleared.
        let before = game.clone();
        cpu_mode(&mut feed, &mut game, 0);
        assert_eq!(game, before);
        assert_eq!(feed, fresh_feed());
        // Report and reset (the mode the game sends): copied and cleared.
        cpu_record(&mut feed, 4, 1, 3, 0);
        cpu_mode(&mut feed, &mut game, lf::MODE_WRITE);
        assert_eq!(game[16 + 2 * 4 + 1], 0xF000_0000 | 1 << 24 | 3);
        assert_eq!(feed, fresh_feed());
        // A device taint under keep: nothing written, nothing cleared (not the taint word either).
        cpu_record(&mut feed, 4, 1, 3, 0);
        feed[lf::FEED_TAINT_AT as usize] = lf::TAINT_DEVICE;
        let (g, f) = (game.clone(), feed.clone());
        assert!(cpu_mode(&mut feed, &mut game, lf::MODE_WRITE | lf::MODE_KEEP));
        assert_eq!((game, feed), (g, f));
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
        let plain = ResForm { handled: true, chain: false, labels: 0 };
        let chain = ResForm { handled: true, chain: true, labels: 0 };
        let (yes, no, nofeed) = (StageLod::On, StageLod::Off { offered: false }, StageLod::NoFeed);
        // Not counted: never looked at, whatever the rest says.
        assert_eq!(tsharp_info(&t(0, 5, 3, 0, 0), &ResForm { labels: lf::estimate::GRADIENT, ..plain }, yes), (0, None));
        // Counted, plainly read: the info word (bank, base, levels - 1, min lod) and no taint.
        let (info, why) = tsharp_info(&t(on, 0x1_0007, 0, 5, 0x180), &plain, yes);
        assert_eq!((info, why), (lf::info_word(7, 0, 6, 0x180), None));
        assert!(info & rdna::translate::LOD_INFO_ENABLED != 0);
        // A counted view with another BASE_LEVEL counts the absolute level (the info word holds the base): no taint, and 5 levels from 2 are
        // levels 2..=6.
        assert_eq!(tsharp_info(&t(on, 1, 2, 6, 0), &plain, yes), (lf::info_word(1, 2, 5, 0), None));
        for base in 0..=14u32 {
            assert_eq!(tsharp_info(&t(on, 9, base, 14, 0), &plain, yes), (lf::info_word(9, base, 15 - base, 0), None), "base {base}");
        }
        // A view whose last level is 15: the absolute level 15 cannot be written (the game reads 15 as none). 14 is the last one.
        assert_eq!(tsharp_info(&t(on, 1, 0, 15, 0), &plain, yes).1, Some(name::LEVEL_15));
        assert_eq!(tsharp_info(&t(on, 1, 7, 15, 0), &plain, yes).1, Some(name::LEVEL_15));
        assert_eq!(tsharp_info(&t(on, 1, 0, 14, 0), &plain, yes).1, None);
        // A multisampled T# holds its sample count in LAST_LEVEL and 0 in BASE_LEVEL (RDNA2 ISA Table 45): one level at 0, never a taint.
        let ms = |last: u32| {
            let mut x = t(on, 1, 0, last, 0);
            x.ty = 14;
            x
        };
        for log2_samples in 0..=3u32 {
            assert_eq!(tsharp_info(&ms(log2_samples), &plain, yes), (lf::info_word(1, 0, 1, 0), None));
        }
        // The stage without the feedback (named by what the device offers).
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, StageLod::Off { offered: true }).1, Some(name::FORM_NOT_FIXED));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, no), (0, Some(name::SUBGROUP_NOT_OFFERED)));
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &plain, nofeed), (0, Some(name::UNAVAILABLE)));
        // A counted T# no form that counts reads (nothing to count) is no taint.
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0), &ResForm::default(), no).1, None);
        // A fractional view minimum LOD is no taint: the chain forms take it as the float (an estimate, labelled).
        assert_eq!(tsharp_info(&t(on, 1, 0, 5, 0x80), &chain, yes), (lf::info_word(1, 0, 6, 0x80), None));
        // The stage's standing from its translation, its feedback address and the device's offer.
        assert_eq!(StageLod::of(true, 0x1000, true), yes);
        assert_eq!(StageLod::of(true, 0, true), nofeed);
        assert_eq!(StageLod::of(false, 0x1000, false), no);
        assert_eq!(StageLod::of(false, 0, true), StageLod::Off { offered: true });
    }

    /// Row by row, the estimate labels a counted T# brings (`tsharp_labels`): the form's own, the base level, the view minimum LOD fraction of a chain
    /// form; nothing for a T# that does not count or no form reads.
    #[test]
    fn the_estimate_labels_of_a_counted_t_sharp() {
        use lf::estimate as e;
        let on = 1 << 25;
        let plain = ResForm { handled: true, chain: false, labels: 0 };
        let chain = ResForm { handled: true, chain: true, labels: 0 };
        let names = |x: &Tsharp, f: &ResForm| e::names(tsharp_labels(x, f)).collect::<Vec<_>>();
        // Nothing: not counted, or no form reads it, or the form has no label and the view is plain.
        assert_eq!(tsharp_labels(&t(0, 5, 3, 7, 0x80), &ResForm { labels: e::LOAD, ..chain }), 0);
        assert_eq!(tsharp_labels(&t(on, 1, 3, 7, 0x80), &ResForm::default()), 0);
        assert_eq!(tsharp_labels(&t(on, 1, 0, 5, 0), &plain), 0);
        assert_eq!(tsharp_labels(&t(on, 1, 0, 5, 0x100), &chain), 0, "a whole-level minimum LOD is no fraction");
        // The base level: any base but 0 where a form counts.
        assert_eq!(names(&t(on, 1, 1, 5, 0), &plain), ["lod_stats_estimate:base_level"]);
        assert_eq!(tsharp_labels(&t(on, 1, 15, 15, 0), &plain), e::BASE_LEVEL);
        let mut msaa = t(on, 1, 0, 3, 0);
        msaa.ty = 15;
        assert_eq!(tsharp_labels(&msaa, &plain), 0, "a multisampled T# has no base level");
        // The fraction, for chain forms only.
        assert_eq!(names(&t(on, 1, 0, 5, 0x80), &chain), ["lod_stats_estimate:view_min_lod_fraction"]);
        assert_eq!(tsharp_labels(&t(on, 1, 0, 5, 0x80), &plain), 0);
        assert_eq!(tsharp_labels(&t(on, 1, 0, 5, 0x1), &chain), e::VIEW_MIN_LOD_FRACTION);
        // The form's own labels come along; get_lod counts nothing but is labelled (it has no `handled`).
        assert_eq!(tsharp_labels(&t(on, 1, 2, 5, 0x80), &ResForm { labels: e::GRADIENT | e::COMPARE, ..chain }), e::GRADIENT | e::COMPARE | e::BASE_LEVEL | e::VIEW_MIN_LOD_FRACTION);
        assert_eq!(tsharp_labels(&t(on, 1, 2, 5, 0x80), &ResForm { handled: false, chain: false, labels: e::GET_LOD }), e::GET_LOD, "no form counts it: no base level, no fraction");
        // The sampler side: a NEAREST mipmap mode may tie.
        assert_eq!(sampler_labels(&lf::sampler_info(0.0, 0.0, 15.0, 16.0, true)), e::NEAREST_TIE);
        assert_eq!(sampler_labels(&lf::sampler_info(0.0, 0.0, 15.0, 16.0, false)), 0);
    }

    /// The census counts each label where it is taken and reports each label's first time once; a label never taken is not in the lines.
    #[test]
    fn the_census_counts_the_labels_it_is_given() {
        use lf::estimate as e;
        let c = Census::new();
        assert!(c.lines().is_empty());
        assert_eq!(c.note(0), 0);
        assert_eq!(c.note(e::GRADIENT | e::FLAGS), e::GRADIENT | e::FLAGS, "both for the first time");
        assert_eq!(c.note(e::GRADIENT), 0, "not the first time");
        assert_eq!(c.note(e::GRADIENT | e::LOAD), e::LOAD);
        assert_eq!(c.lines(), vec![("lod_stats_estimate:gradient", 3), ("lod_stats_estimate:load", 1), ("lod_stats_estimate:flags", 1)]);
        // Every label has a slot of its own.
        let all = Census::new();
        for (bit, _) in e::ALL {
            all.note(bit);
        }
        assert_eq!(all.lines().len(), e::ALL.len());
        assert!(all.lines().iter().all(|l| l.1 == 1));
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
        // Every form that counts is wanted: a gradient, a comparison, a gather, a load, an implicit one outside a pixel stage (the base level).
        for form in ["image_sample_d", "image_sample_c", "image_sample_cl", "image_gather4", "image_load", "image_load_mip", "image_store", "image_atomic_add"] {
            assert!(stage_wants(&all, true, &program(form), Stage::Compute), "{form}");
        }
        assert!(stage_wants(&all, true, &frag, Stage::Compute));
        // Nothing to count: image_get_lod (no texel) and a program with no sample at all.
        assert!(!stage_wants(&all, true, &program("image_get_lod"), Stage::Fragment));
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
        use lf::estimate as e;
        // The image (resource 0) is handled by every counted form; the sampler of a bias, explicit, level zero or gradient sample carries the chain.
        let f = forms("image_sample", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (true, false, 0));
        assert!(f.iter().all(|r| !r.chain));
        let f = forms("image_sample_l", Stage::Compute);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (true, true, 0));
        assert!(f.iter().skip(1).any(|r| r.chain), "the sampler resource");
        let f = forms("image_sample_lz", Stage::Fragment);
        assert!(f[0].chain && f[0].handled);
        // The forms with a rule of their own are handled, labelled, and the gradient reads the sampler's words.
        let f = forms("image_sample_d", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (true, true, e::GRADIENT));
        assert!(f.iter().skip(1).any(|r| r.chain), "the gradient's sampler");
        let f = forms("image_sample_c", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (true, false, e::COMPARE));
        let f = forms("image_sample_cl", Stage::Fragment);
        assert_eq!(f[0].labels, e::LOD_CLAMP);
        let f = forms("image_gather4", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].labels), (true, e::GATHER));
        let f = forms("image_sample", Stage::Compute);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (true, false, e::IMPLICIT_OUTSIDE_PIXEL));
        let f = forms("image_load_mip", Stage::Compute);
        assert_eq!((f[0].handled, f[0].labels), (true, e::LOAD));
        let f = forms("image_store", Stage::Compute);
        assert_eq!((f[0].handled, f[0].labels), (true, e::STORE));
        let f = forms("image_atomic_add", Stage::Compute);
        assert_eq!((f[0].handled, f[0].labels), (true, e::ATOMIC));
        // image_get_lod fetches no texel: labelled, nothing counted.
        let f = forms("image_get_lod", Stage::Fragment);
        assert_eq!((f[0].handled, f[0].chain, f[0].labels), (false, false, e::GET_LOD));
    }

    #[test]
    fn the_push_words_and_the_unchanged_cases() {
        let p = push_words(0x11_2233_4455_6677, 0xAA_BBCC_DDEE_FF00, lf::MODE_WRITE, 0x1_0000_0010, 9);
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

    /// The flags as `sceAgcDcbGetLodStats` packs them (`hle/libs/agc_cmd.rs`).
    fn packed(cache_policy: u32, report_and_reset: u32, reset_force: u32, reset_cnt: u32, interval: u32) -> u32 {
        (cache_policy & 3) << 28 | (report_and_reset & 1) << 19 | (reset_force & 1) << 18 | (reset_cnt & 0xFF) << 10 | (interval & 0xFF) << 2
    }

    #[test]
    fn the_library_flags_round_trip() {
        let game = 0x4_0000_0000u64;
        for cp in 0..4u32 {
            for rr in 0..2u32 {
                for fr in 0..2u32 {
                    for rc in [0u32, 1, 0x80, 0xFF] {
                        for iv in [0u32, 1, 0x80, 0xFF] {
                            let flags = packed(cp, rr, fr, rc, iv);
                            let f = PacketFlags::decode(flags);
                            assert_eq!((f.cache_policy, f.report_and_reset, f.reset_force, f.reset_cnt, f.interval, f.reserved), (cp, rr == 1, fr == 1, rc, iv, 0), "{flags:#x}");
                            // Every value of every field has a reading: report unless a reset alone is asked, reset when the report bit or a reset field
                            // says so; exactly what the game sends (report and reset, the rest zero) is no estimate.
                            let reset_asked = fr == 1 || rc != 0;
                            let (report, reset) = (rr == 1 || !reset_asked, rr == 1 || reset_asked);
                            let exact = rr == 1 && fr == 0 && rc == 0 && iv == 0;
                            let p = plan_packet(&mut Interval::default(), game, 0x1000, flags).unwrap().unwrap();
                            assert_eq!((p.write, p.reset, p.labels != 0), (report, reset, !exact), "{flags:#x}");
                        }
                    }
                }
            }
        }
        // Every reserved bit (0..1, 20..27, 30..31) is seen as reserved and is refused, with the report bit set or not.
        for bit in [0u32, 1, 20, 21, 22, 23, 24, 25, 26, 27, 30, 31] {
            let flags = FLAGS_REPORT_AND_RESET | 1 << bit;
            assert_eq!(PacketFlags::decode(flags).reserved, 1 << bit);
            assert_eq!(plan_packet(&mut Interval::default(), game, 0x1000, flags), Err(name::FLAGS), "bit {bit}");
            assert_eq!(plan_packet(&mut Interval::default(), game, 0x1000, 1 << bit), Err(name::FLAGS), "bit {bit}");
        }
    }

    #[test]
    fn a_refused_packet_taints_the_next_interval() {
        let game = 0x4_0000_0000u64;
        let good = FLAGS_REPORT_AND_RESET;
        for refused in [(game, 0x1000, 1), (game + 4, 0x1000, good), (game, 0x100, good)] {
            let mut iv = Interval::default();
            assert!(plan_packet(&mut iv, refused.0, refused.1, refused.2).is_err());
            // The next good packet resets only and names the refusal.
            let p = plan_packet(&mut iv, game, 0x1000, good).unwrap().unwrap();
            assert_eq!((p.write, p.taints.as_slice()), (false, &[packet_name::AFTER_REFUSED][..]), "{refused:x?}");
            // And the one after it is clean again.
            assert!(plan_packet(&mut iv, game, 0x1000, good).unwrap().unwrap().write);
        }
        // Must change nothing: no buffer names nothing and notes nothing.
        let mut iv = Interval::default();
        assert_eq!(plan_packet(&mut iv, 0, 0x1000, 1), Ok(None));
        assert!(iv.is_clean());
    }

    #[test]
    fn a_taint_of_another_queue_stays_until_its_work_completed() {
        let game = 0x4_0000_0000u64;
        let good = FLAGS_REPORT_AND_RESET;
        let mut iv = Interval::default();
        // The graphics stream's own entry and an entry of the packet's own slot (batch not done: it is in the stream) are taken at once.
        iv.note(name::LEVEL_15);
        iv.note_at(name::TABLE_OVERFLOW, Some((0, 99)));
        // Work of queue 1, batch 5.
        iv.note_at(name::FORM_NOT_FIXED, Some((1, 5)));
        iv.note_at(name::FORM_NOT_FIXED, Some((1, 3))); // the same name and queue: the newest batch decides
        let p = super::plan_packet(&mut iv, game, 0x1000, good, 0, &|q| if q == 1 { 4 } else { 0 }).unwrap().unwrap();
        assert!(!p.write);
        assert_eq!(p.taints, vec![name::LEVEL_15, name::TABLE_OVERFLOW, name::FORM_NOT_FIXED]);
        assert!(!iv.is_clean(), "queue 1's work is not complete: the entry stays");
        // The next packet: still not complete (4), so it is tainted again and keeps the entry.
        let p = super::plan_packet(&mut iv, game, 0x1000, good, 0, &|_| 4).unwrap().unwrap();
        assert_eq!((p.write, p.taints.as_slice()), (false, &[name::FORM_NOT_FIXED][..]));
        assert!(!iv.is_clean());
        // Complete (5): tainted once more and the entry is taken.
        let p = super::plan_packet(&mut iv, game, 0x1000, good, 0, &|_| 5).unwrap().unwrap();
        assert_eq!((p.write, p.taints.as_slice()), (false, &[name::FORM_NOT_FIXED][..]));
        assert!(iv.is_clean());
        // The third packet is clean.
        assert!(super::plan_packet(&mut iv, game, 0x1000, good, 0, &|_| 5).unwrap().unwrap().write);
        // The packet of queue 1 takes the entries of its own slot at once, whatever is done.
        iv.note_at(name::FORM_NOT_FIXED, Some((1, 50)));
        let p = super::plan_packet(&mut iv, game, 0x1000, good, 1, &|_| 0).unwrap().unwrap();
        assert_eq!(p.taints, vec![name::FORM_NOT_FIXED]);
        assert!(iv.is_clean());
        // Entries of different queues with one name are two entries.
        iv.note_at(name::FORM_NOT_FIXED, Some((1, 5)));
        iv.note_at(name::FORM_NOT_FIXED, Some((2, 6)));
        let p = super::plan_packet(&mut iv, game, 0x1000, good, 0, &|q| if q == 1 { 5 } else { 0 }).unwrap().unwrap();
        assert_eq!(p.taints, vec![name::FORM_NOT_FIXED]);
        assert!(!iv.is_clean(), "queue 2's entry stays");
    }

    #[test]
    fn two_packets_each_report_their_own_interval() {
        let mut feed = fresh_feed();
        let mut game_a = game_words();
        let mut game_b = game_words();
        cpu_record(&mut feed, 3, 2, 10, 0);
        assert!(!cpu_resolve(&mut feed, &mut game_a, true));
        cpu_record(&mut feed, 9, 4, 6, 1);
        assert!(!cpu_resolve(&mut feed, &mut game_b, true));
        let high = |g: &[u32], b: usize| g[16 + 2 * b + 1];
        // The first packet holds bank 3 only, the second bank 9 only: no carry between them.
        assert_eq!(high(&game_a, 3), 0xF000_0000 | 2 << 24 | 10);
        assert_eq!(high(&game_a, 9), 0xF000_0000 | 15 << 24);
        assert_eq!(high(&game_b, 3), 0xF000_0000 | 15 << 24);
        assert_eq!(high(&game_b, 9), 0xF000_0000 | 4 << 24 | 6);
    }

    #[test]
    fn the_reset_leaves_every_bank_at_15_and_0() {
        let mut feed = fresh_feed();
        let mut game = game_words();
        for bank in 0..lf::FEED_BANKS {
            cpu_record(&mut feed, bank, bank % 15, bank + 1, bank % lf::FEED_SLOTS);
        }
        assert_ne!(feed, fresh_feed());
        cpu_resolve(&mut feed, &mut game, true);
        assert_eq!(feed, fresh_feed());
        assert!(feed[lf::FEED_MIPS_AT as usize..(lf::FEED_MIPS_AT + lf::FEED_BANKS) as usize].iter().all(|m| *m == lf::NO_MIP));
        // A packet that only resets (a tainted interval) leaves them so too.
        cpu_record(&mut feed, 5, 1, 1, 0);
        cpu_resolve(&mut feed, &mut game, false);
        assert_eq!(feed, fresh_feed());
    }

    #[test]
    fn lod_counter_reads_every_bank_and_both_enables() {
        for bank in 0..=255u32 {
            // Counting off: no counter, whatever the bank field (and every other bit) holds.
            assert_eq!(lod_counter(&[0, 0, 0, 0, 0, !(1 << 25), bank | 0xFFFF_FF00 & !0xFF, 0]), None);
            // Counting on: the bank; every other bit of words 5 and 6 leaves it unchanged.
            assert_eq!(lod_counter(&[0, 0, 0, 0, 0, 1 << 25, bank, 0]), Some(bank as u8));
            assert_eq!(lod_counter(&[0, 0, 0, 0, 0, 0xFFFF_FFFF, bank | 0xFFFF_FF00, 0]), Some(bank as u8));
            assert_eq!(lod_counter(&[0, 0, 0, 0, 0, 1 << 25 | 0x0100_0001, bank | 1 << 8, 0xFFFF_FFFF]), Some(bank as u8));
        }
    }

    // -----------------------------------------------------------------------------------------------------------------------------
    // A compute dispatch (`ComputeLod`, `compute_image_info`, `compute_table_entry`, `compute_gpu_resolved`)
    // -----------------------------------------------------------------------------------------------------------------------------

    /// The standing of a dispatch of a program stored with the feedback (`translated`), the device's buffer and offer, on the graphics queue or not.
    fn lod(translated: bool, feed: u64, offered: bool, gfx: bool) -> ComputeLod {
        ComputeLod::of(translated, feed, offered, gfx)
    }

    /// `compute_image_info`'s answer and the names it noted.
    fn info_of(t: &Tsharp, form: &ResForm, l: &ComputeLod) -> (u32, Vec<&'static str>) {
        let mut noted = Vec::new();
        let info = compute_image_info(t, form, l, &mut |w| noted.push(w));
        (info, noted)
    }

    #[test]
    fn a_compute_dispatch_s_standing_follows_its_program_the_buffer_and_the_device() {
        let on = lod(true, 0x7000, true, true);
        assert_eq!(on.stage, StageLod::On);
        assert_eq!((on.feed(0x7000), on.block_extra()), (0x7000, 2));
        // Stored with the feedback, but the engine made no buffer: translated, counts nothing (the shader sees no address).
        let nofeed = lod(true, 0, true, true);
        assert_eq!((nofeed.stage, nofeed.feed(0), nofeed.block_extra()), (StageLod::NoFeed, 0, 2));
        // Stored with it, the device does not offer it (a store of another device): no address, named by what the device lacks.
        let nodev = lod(true, 0x7000, false, true);
        assert_eq!((nodev.stage, nodev.feed(0x7000)), (StageLod::Off { offered: false }, 0));
        // Stored without it: nothing changes (no extra dword, no address).
        let plain = lod(false, 0x7000, true, true);
        assert_eq!((plain.stage, plain.feed(0x7000), plain.block_extra()), (StageLod::Off { offered: true }, 0, 0));
    }

    #[test]
    fn the_feed_address_goes_where_a_stage_of_the_fixed_layout_has_it() {
        let code = program("image_sample_l");
        let plan = rdna::analysis::analyze(&code, 24, 0);
        let at = rdna::translate::lod_feed_offset(&plan) as usize;
        assert_eq!(at as u32, rdna::translate::sgpr_data_dwords_bindless(&plan) + 1);
        let mut block = vec![0u32; at + 2];
        put_compute_feed(&mut block, &plan, 0x1234_5678_9ABC_DEF0);
        assert_eq!((block[at], block[at + 1]), (0x9ABC_DEF0, 0x1234_5678));
        assert!(block[..at].iter().all(|w| *w == 0), "nothing before the address is touched");
    }

    #[test]
    fn a_counted_t_sharp_of_a_dispatch_is_counted_where_its_form_is_sourced_and_named_where_it_is_not() {
        let on = 1 << 25;
        let handled = ResForm { handled: true, chain: false, labels: 0 };
        let chain = ResForm { handled: true, chain: true, labels: 0 };
        let gfx = lod(true, 0x7000, true, true);
        // Not counted: nothing, whatever the form says, in every standing.
        for l in [gfx, lod(true, 0, true, true), lod(true, 0x7000, false, true), lod(false, 0x7000, true, true), lod(true, 0x7000, true, false)] {
            assert_eq!(info_of(&t(0, 5, 3, 0, 0), &ResForm { labels: lf::estimate::GRADIENT, ..handled }, &l), (0, vec![]));
        }
        // Counted, read by a form that counts, on the graphics queue: its info word, no taint. Every bank 0..=255.
        for bank in [0u32, 1, 7, 127, 128, 254, 255] {
            let (info, noted) = info_of(&t(on, bank, 0, 5, 0x180), &handled, &gfx);
            assert_eq!((info, noted), (lf::info_word(bank, 0, 6, 0x180), vec![]), "bank {bank}");
        }
        // Every level count the field holds (1 to 15), and the view's minimum LOD without a fraction.
        for last in 0..=14u32 {
            assert_eq!(info_of(&t(on, 1, 0, last, 0x100), &chain, &gfx), (lf::info_word(1, 0, last + 1, 0x100), vec![]));
        }
        // A base level, and a fractional view minimum read by a chain form, are counted (estimates, labelled in the census), not named as taints.
        assert_eq!(info_of(&t(on, 1, 2, 5, 0), &handled, &gfx), (lf::info_word(1, 2, 4, 0), vec![]));
        assert_eq!(info_of(&t(on, 1, 0, 5, 0x80), &chain, &gfx), (lf::info_word(1, 0, 6, 0x80), vec![]));
        // 16 levels (the absolute level 15 is the game's "none") stays named.
        assert_eq!(info_of(&t(on, 1, 0, 15, 0), &handled, &gfx), (0, vec![name::LEVEL_15]));
        // Every form with a rule of its own is counted: handled, whatever its labels (the census takes them where the dispatch runs).
        for label in lf::estimate::ALL.map(|(b, _)| b) {
            let labelled = ResForm { handled: true, chain: false, labels: label };
            assert_eq!(info_of(&t(on, 1, 0, 5, 0), &labelled, &gfx), (lf::info_word(1, 0, 6, 0), vec![]), "{label:#x}");
        }
        // image_get_lod alone (labelled, nothing to count) and a counted T# no instruction of the program reads: no info word, no taint.
        assert_eq!(info_of(&t(on, 1, 0, 5, 0), &ResForm { handled: false, chain: false, labels: lf::estimate::GET_LOD }, &gfx), (0, vec![]));
        assert_eq!(info_of(&t(on, 1, 0, 5, 0), &ResForm::default(), &gfx), (0, vec![]));
        // The device does not offer it, or the engine has no buffer: named, nothing counted.
        assert_eq!(info_of(&t(on, 1, 0, 5, 0), &handled, &lod(true, 0x7000, false, true)), (0, vec![name::SUBGROUP_NOT_OFFERED]));
        assert_eq!(info_of(&t(on, 1, 0, 5, 0), &handled, &lod(true, 0, true, true)), (0, vec![name::UNAVAILABLE]));
        // A queue that is not the graphics queue: counted, and named (no source orders it against the packet).
        assert_eq!(info_of(&t(on, 1, 0, 5, 0), &handled, &lod(true, 0x7000, true, false)), (lf::info_word(1, 0, 6, 0), vec![name::OTHER_QUEUE]));
    }

    #[test]
    fn a_program_stored_without_the_feedback_names_every_counted_t_sharp_as_it_did() {
        let on = 1 << 25;
        let plain = lod(false, 0x7000, true, true);
        // Whatever the form, the queue and the bank: the same name, no info word.
        for form in [ResForm::default(), ResForm { handled: true, chain: true, labels: 0 }, ResForm { handled: false, chain: false, labels: lf::estimate::GRADIENT }] {
            for gfx in [true, false] {
                let l = lod(false, 0x7000, true, gfx);
                assert_eq!(info_of(&t(on, 9, 0, 5, 0), &form, &l), (0, vec![name::FORM_NOT_FIXED]));
            }
        }
        // `taint_compute_image` (the earlier call) says the same for the T# it is given.
        assert_eq!(plain.stage, StageLod::Off { offered: true });
    }

    #[test]
    fn a_table_entry_has_an_info_word_of_its_own_only_up_to_the_fixed_length() {
        let on = 1 << 25;
        let chain = ResForm { handled: true, chain: true, labels: 0 };
        let gfx = lod(true, 0x7000, true, true);
        let entry = |k: usize, l: &ComputeLod, t: &Tsharp| {
            let mut noted = Vec::new();
            let r = compute_table_entry(t, k, &chain, l, &mut |w| noted.push(w));
            (r, noted)
        };
        let counted = t(on, 3, 0, 5, 0);
        for k in [0usize, 1, 62, 63] {
            assert_eq!(entry(k, &gfx, &counted), (Some(lf::info_word(3, 0, 6, 0)), vec![]), "entry {k}");
        }
        // A counted entry past the first 64: no word of its own, named. An uncounted one is nothing.
        for k in [64usize, 65, 200] {
            assert_eq!(entry(k, &gfx, &counted), (None, vec![name::TABLE_OVERFLOW]), "entry {k}");
            assert_eq!(entry(k, &gfx, &t(0, 3, 0, 5, 0)), (None, vec![]), "entry {k}");
        }
        // Stored without the feedback: every counted entry is named as before.
        let plain = lod(false, 0, true, true);
        for k in [0usize, 63, 64] {
            assert_eq!(entry(k, &plain, &counted).1, vec![name::FORM_NOT_FIXED], "entry {k}");
            assert_eq!(entry(k, &plain, &t(0, 3, 0, 5, 0)).1, Vec::<&str>::new());
        }
    }

    #[test]
    fn a_descriptor_a_shader_wrote_is_named_where_the_feedback_would_have_counted_it() {
        let handled = ResForm { handled: true, chain: false, labels: 0 };
        let chain = ResForm { handled: true, chain: true, labels: 0 };
        let refused = ResForm { handled: false, chain: false, labels: lf::estimate::GET_LOD };
        let named = |sampler: bool, form: &ResForm, l: &ComputeLod| {
            let mut noted = Vec::new();
            compute_gpu_resolved(sampler, form, l, &mut |w| noted.push(w));
            noted
        };
        let on = lod(true, 0x7000, true, true);
        assert_eq!(named(false, &handled, &on), vec![name::TSHARP_GPU_RESOLVED]);
        assert_eq!(named(false, &refused, &on), vec![name::TSHARP_GPU_RESOLVED]);
        assert_eq!(named(false, &ResForm::default(), &on), Vec::<&str>::new());
        assert_eq!(named(true, &chain, &on), vec![name::SSHARP_GPU_RESOLVED]);
        assert_eq!(named(true, &handled, &on), Vec::<&str>::new(), "a sampler a plain form reads gives no level");
        assert_eq!(named(false, &handled, &lod(true, 0, true, true)), vec![name::TSHARP_GPU_RESOLVED]);
        assert_eq!(named(false, &handled, &lod(true, 0x7000, false, true)), vec![name::SUBGROUP_NOT_OFFERED]);
        // Stored without the feedback: what it had (nothing).
        assert_eq!(named(false, &handled, &lod(false, 0x7000, true, true)), Vec::<&str>::new());
        assert_eq!(named(true, &chain, &lod(false, 0x7000, true, true)), Vec::<&str>::new());
        // A sampler's info is asked of the engine only by a program with the feedback and its buffer, for a chain form.
        let s = [0u32; 4];
        assert_eq!(compute_sampler_info(&s, &chain, &lod(false, 0x7000, true, true)), None);
        assert_eq!(compute_sampler_info(&s, &chain, &lod(true, 0, true, true)), None);
        assert_eq!(compute_sampler_info(&s, &handled, &on), None);
    }
}
