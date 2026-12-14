//! Lane D's own picture (test tool): `dsport --native-replay <save> --frame <i> --textures [--out <dir>]`.
//!
//! No game and no boot. The save's blocks are mapped into this process (as the census does), the native reader
//! walks every queue, and at each draw the native stage decoder reads the textures, samplers and targets the
//! draw uses. Each distinct T# goes through the native [`NativeImages`] on the real device (the same
//! detile, upload and view code the seam's store runs), each colour and depth target is made from the draw's
//! registers, and every surface is read back from the card. The sheet is `textures-<i>.png`: one tile per surface
//! (the viewed mip of the first layer, fitted to 256 px, alpha over a checker; a magenta frame: the surface named holes, an orange frame: only its target start contents are unproven), numbered as in `textures-<i>.txt`, which
//! lists each surface with its state and every hole it named. The previous sheet is kept as `textures-<i>-prev.png`.
//!
//! Only the sheet's readers live here: a recorder with the minimum the store needs (layouts and a submit), the
//! arena over the mapped blocks, and the colour conversions of a few formats (BC1, BC3, BC4, BC5 are decoded here
//! to be looked at; the other block formats show as a flat tile).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::{Dim, NativeImages, TextureSpec, format_table, texture_spec_with, unread_field};
use crate::gpu::native_frame::census::map_frame;
use crate::gpu::native_frame::compute::GuestRange;
use crate::gpu::native_frame::effects::{FlipInfo, Host, LabelBook};
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::issue::seam::{Arena, BufRef, Hole, HoleSink, ImageStore, Io, Recorder, Use, hole};
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::regs::Regs;
use crate::gpu::native_frame::{savefmt, trace};
use crate::gpu::desc::Resolved;
use crate::gpu::native_frame::census::{STAGE_MEM, clean_copy, refusal_text};
use crate::gpu::native_frame::stagedecode::{self, DeviceFacts, NativeStages};
use crate::gpu::vk::ctx;
use crate::hle::libs::agc_cmd::op;
use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const USAGE: &str = "usage: dsport --native-replay <save dir> --frame <i> --textures [--out <dir>]";
const UNSET: u32 = 0xDEAD_5E7F;
const MAGIC: u32 = 0x3433_3231;
const TILE: u32 = 256;
const COLUMNS: u32 = 6;

/// The one-line hook of `replay_cli::replay_main`: `Some(exit code)` when the arguments name `--textures`.
pub fn hook(args: &[String]) -> Option<i32> {
    if !args.iter().any(|a| a == "--textures") {
        return None;
    }
    Some(match run_args(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("native-textures: {e}");
            2
        }
    })
}

fn run_args(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let save = PathBuf::from(it.next().filter(|a| !a.starts_with("--")).ok_or(USAGE)?);
    let (mut frame, mut out) = (None, PathBuf::from("native-textures-out"));
    while let Some(a) = it.next() {
        match a.as_str() {
            "--frame" => frame = Some(it.next().and_then(|v| v.parse::<usize>().ok()).ok_or(USAGE)?),
            "--out" => out = PathBuf::from(it.next().ok_or(USAGE)?),
            "--textures" => {}
            other => return Err(format!("unknown argument {other}. {USAGE}")),
        }
    }
    run(&save, frame.ok_or(USAGE)?, &out)
}

// ---------------------------------------------------------------------------------------------
// The walk (as the census does it)
// ---------------------------------------------------------------------------------------------

struct MirrorHost {
    inner: Arc<FileHost>,
}

impl MirrorHost {
    fn mirror(&self, a: u64, bytes: &[u8]) {
        if crate::mem::readable(a, bytes.len() as u64) {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), a as *mut u8, bytes.len()) };
        }
    }
}

impl Host for MirrorHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.inner.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.inner.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        self.inner.rd32(a)
    }
    fn rd64(&self, a: u64) -> u64 {
        self.inner.rd64(a)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.inner.wr32(a, v);
        self.mirror(a, &v.to_le_bytes());
    }
    fn wr64(&self, a: u64, v: u64) {
        self.inner.wr64(a, v);
        self.mirror(a, &v.to_le_bytes());
    }
    fn note_clear_regs(&self, regs: Option<crate::gpu::native_frame::metaclear::ClearRegs>) {
        self.inner.note_clear_regs(regs);
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        self.inner.fill32(a, v, dwords);
        if dwords <= 1 << 20 {
            let bytes: Vec<u8> = (0..dwords).flat_map(|_| v.to_le_bytes()).collect();
            self.mirror(a, &bytes);
        }
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.inner.copy(dst, src, bytes);
        if bytes <= 1 << 20 && crate::mem::readable(src, bytes) && crate::mem::readable(dst, bytes) {
            unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, bytes as usize) };
        }
    }
    fn clock(&self) -> u64 {
        self.inner.clock()
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, ctx: u32) {
        self.inner.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.inner.flip(handle, index, arg)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.inner.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.inner.note_flip()
    }
    fn pause(&self, spins: u32) {
        self.inner.pause(spins)
    }
    fn wait_budget(&self) -> Duration {
        Duration::ZERO
    }
}

/// The header laid out after the code at `code`, registered as the game's own registration did.
fn register_header(code: u64) {
    let rd = |a: u64| -> Option<u32> { crate::mem::readable(a, 4).then(|| unsafe { std::ptr::read_unaligned(a as *const u32) }) };
    for k in 1..=0x400u64 {
        let h = code + 256 * k;
        if rd(h) != Some(MAGIC) || rd(h + 4) != Some(0x18) {
            continue;
        }
        let Some(size) = rd(h + 0x44) else { continue };
        if code + ((size as u64 + 255) & !255) != h {
            continue;
        }
        let _ = crate::hle::libs::agc::register_saved_shader(h, code);
        return;
    }
}

/// What the draws of the frame use, in first-use order.
#[derive(Default)]
struct Found {
    /// Distinct T# words, with the first draw's address and how many draws use them.
    textures: Vec<([u32; 8], u64, u32)>,
    samplers: Vec<([u32; 4], u32)>,
    /// The register file of each draw that names a target set not seen before.
    targets: Vec<Regs>,
    target_keys: Vec<Vec<u32>>,
    draws: u32,
}

struct Hooked {
    shared: Arc<Mutex<Found>>,
    registered: HashMap<u64, ()>,
    /// The native stage decode (no device), over the mapped blocks (`STAGE_MEM`).
    stages: NativeStages,
}

impl CommandHook for Hooked {
    fn command(&mut self, c: &CommandCtx) {
        if !matches!(c.opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_MULTI_AUTO | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI) {
            return;
        }
        let clean = clean_copy(c.regs);
        let mut f = self.shared.lock();
        f.draws += 1;
        let es = stagedecode::vertex_addr(&clean.0);
        let ps = stagedecode::pixel_addr(&clean.0);
        let mut prepared = Vec::new();
        if es != 0 {
            if self.registered.insert(es, ()).is_none() {
                register_header(es);
            }
            prepared.push(self.stages.vertex_stage(&clean.0, &STAGE_MEM, None).map(Some));
        }
        if ps != 0 {
            if self.registered.insert(ps, ()).is_none() {
                register_header(ps);
            }
            prepared.push(self.stages.pixel_stage(&clean.0, &STAGE_MEM));
        }
        for p in prepared.into_iter().filter_map(|r| r.ok().flatten()) {
            for r in p.resources.iter() {
                let tex: Vec<[u32; 8]> = match r {
                    Resolved::Image(t) => vec![t.raw],
                    Resolved::ImageTable(e) => e.iter().flatten().map(|t| t.raw).collect(),
                    Resolved::Sampler(s) => {
                        match f.samplers.iter_mut().find(|(w, _)| w == s) {
                            Some(e) => e.1 += 1,
                            None => f.samplers.push((*s, 1)),
                        }
                        continue;
                    }
                    _ => continue,
                };
                for w in tex {
                    match f.textures.iter_mut().find(|(x, _, _)| *x == w) {
                        Some(e) => e.2 += 1,
                        None => f.textures.push((w, c.at, 1)),
                    }
                }
            }
        }
        // The target set: the CB and DB registers that name it.
        let key: Vec<u32> = (0..8u32).flat_map(|i| [0x28C60u32, 0x28C70, 0x28EC0, 0x28EE0].map(|b| clean.ctx(b + if b < 0x28EC0 { 0x3C * i } else { 4 * i }))).chain([0x28040, 0x28044, 0x28048, 0x2801C].map(|a| clean.ctx(a))).collect();
        if !f.target_keys.contains(&key) {
            f.target_keys.push(key);
            f.targets.push(clean.0.clone());
        }
    }
}

fn walk(records: &[trace::Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), shared: &Arc<Mutex<Found>>, seeds: &[(u32, savefmt::RegSeed)]) {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                rd.regs.ctx.fill(UNSET);
                rd.regs.sh.fill(UNSET);
                rd.regs.uc.fill(UNSET);
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hooked { shared: shared.clone(), registered: HashMap::new(), stages: NativeStages::with_device(false, DeviceFacts::default()) }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The arena, the sink and the recorder the store needs here
// ---------------------------------------------------------------------------------------------

/// The frame's blocks as `map_frame` mapped them into this process.
struct MappedArena {
    holes: Vec<(String, u64)>,
}

impl Arena for MappedArena {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
        Err(hole::ARENA_GAP)
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if !crate::mem::readable(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        unsafe { std::ptr::copy_nonoverlapping(r.base as *const u8, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
    fn save_hole(&self, r: GuestRange) -> Option<&str> {
        self.holes.iter().find(|(_, a)| *a >= r.base && *a < r.base + r.len).map(|(n, _)| n.as_str())
    }
}

#[derive(Default)]
struct Holes(Vec<Hole>);

impl HoleSink for Holes {
    fn hole(&mut self, h: Hole) {
        self.0.push(h);
    }
}

struct Rec {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    layouts: HashMap<vk::Image, vk::ImageLayout>,
}

impl Rec {
    fn new() -> Result<Rec, String> {
        let c = ctx();
        unsafe {
            let pool = c.device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(c.queue_family), None).map_err(vk_lost("vkCreateCommandPool")).map_err(|e| format!("command pool: {e}"))?;
            let cmd = c.device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vk_lost("vkAllocateCommandBuffers")).map_err(|e| format!("command buffer: {e}"))?[0];
            let fence = c.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(vk_lost("vkCreateFence")).map_err(|e| format!("fence: {e}"))?;
            let mut r = Rec { pool, cmd, fence, layouts: HashMap::new() };
            r.begin()?;
            Ok(r)
        }
    }

    fn begin(&mut self) -> Result<(), String> {
        unsafe { ctx().device.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vk_lost("vkBeginCommandBuffer")) }.map_err(|e| format!("begin: {e}"))
    }

    /// Submits what is recorded, waits for it, and opens the buffer again.
    fn flush(&mut self) -> Result<(), String> {
        let c = ctx();
        unsafe {
            let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
            c.device.end_command_buffer(self.cmd).map_err(vk_lost("vkEndCommandBuffer")).map_err(|e| format!("end: {e}"))?;
            c.device.reset_fences(&[self.fence]).map_err(vk_lost("vkResetFences")).map_err(|e| format!("reset fence: {e}"))?;
        }
        c.submit(self.cmd, &[], &[], self.fence)?;
        unsafe {
            c.device.wait_for_fences(&[self.fence], true, 60_000_000_000).map_err(vk_lost("vkWaitForFences")).map_err(|e| format!("the fence did not signal in 60 s: {e}"))?;
            c.device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty()).map_err(vk_lost("vkResetCommandPool")).map_err(|e| format!("reset pool: {e}"))?;
        }
        self.begin()
    }
}

impl Recorder for Rec {
    fn cmd(&mut self) -> vk::CommandBuffer {
        self.cmd
    }
    fn buffer_use(&mut self, _b: BufRef, _u: Use) {}
    fn image_use(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, u: Use) {
        let new = match u {
            Use::Read => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Use::Write => vk::ImageLayout::GENERAL,
            Use::Color => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            Use::Depth { .. } | Use::DepthSplit { .. } => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            Use::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            Use::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            Use::Indirect => vk::ImageLayout::GENERAL,
        };
        let old = self.layouts.insert(image, new).unwrap_or(vk::ImageLayout::UNDEFINED);
        let b = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(old)
            .new_layout(new)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS });
        unsafe { ctx().device.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]) };
    }
    fn cp_write(&mut self, _dst: BufRef, _words: &[u32]) -> Result<(), &'static str> {
        Err("no_device")
    }
    fn cp_copy(&mut self, _src: BufRef, _dst: BufRef) -> Result<(), &'static str> {
        Err("no_device")
    }
    fn cp_fill(&mut self, _dst: BufRef, _value: u32) -> Result<(), &'static str> {
        Err("no_device")
    }
    fn read_back(&mut self, _src: BufRef, _out: &mut [u8]) -> Result<(), &'static str> {
        Err("no_device")
    }
}

impl Drop for Rec {
    fn drop(&mut self) {
        let c = ctx();
        unsafe {
            c.wait_idle();
            c.device.destroy_fence(self.fence, None);
            c.device.destroy_command_pool(self.pool, None);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// One tile of the sheet: what the surface is and what came back.
struct Item {
    label: String,
    base: u64,
    format: vk::Format,
    /// The viewed level and layer, and their size.
    level: u32,
    layer: u32,
    width: u32,
    height: u32,
    line: String,
}

fn run(dir: &Path, frame: usize, out: &Path) -> Result<(), String> {
    let save = Arc::new(Save::open(dir)?);
    if frame >= save.meta.frames {
        return Err(format!("frame {frame} is not in this save ({} frames)", save.meta.frames));
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    crate::gpu::vk::init().map_err(|e| format!("Vulkan: {e}"))?;
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    let (blocks, bytes, problems) = map_frame(&save, frame)?;
    let shared = Arc::new(Mutex::new(Found::default()));
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    host.reset(frame)?;
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?;
    walk(&records, mirror, &move |a, w| h2.put(a, w), &shared, seeds.as_deref().unwrap_or(&[]));
    let found = Arc::try_unwrap(shared).map_err(|_| "found still shared".to_string())?.into_inner();

    let arena = MappedArena { holes: save.meta.holes[frame].clone() };
    let (mut holes, mut rec, mut images) = (Holes::default(), Rec::new()?, NativeImages::new());
    images.texture_decode.lax_unread = true;
    let mut text = String::new();
    let _ = writeln!(text, "# native textures, save {} frame {frame} (screen {}); {blocks} blocks, {:.1} MiB mapped; {} draws", dir.display().to_string().rsplit(['/', '\\']).next().unwrap_or(""), save.meta.screen, bytes as f64 / 1048576.0, found.draws);
    for p in &problems {
        let _ = writeln!(text, "map_problem {p}");
    }
    let mut items: Vec<Item> = Vec::new();
    let mut refused: Vec<String> = Vec::new();
    {
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        // Targets first, as the walk meets them (a depth target is sampled later as a texture).
        let mut target_errs: Vec<String> = Vec::new();
        for regs in &found.targets {
            for slot in 0..8 {
                match images.color_target(&mut io, regs, slot) {
                    Ok(s) => {
                        if !items.iter().any(|i| i.base == s.base) {
                            let n = items.len() + 1;
                            items.push(Item { label: format!("C{n}"), base: s.base, format: s.format, level: 0, layer: 0, width: s.extent.width, height: s.extent.height, line: format!("C{n} {:#x} {:?} {}x{} colour target slot {slot}", s.base, s.format, s.extent.width, s.extent.height) });
                        }
                    }
                    Err(crate::gpu::native_frame::images::name::TARGET_UNBOUND) => {}
                    Err(e) => {
                        let r = |o: u32| regs.ctx[((0x28C60 + 0x3C * slot + o - 0x28000) / 4) as usize];
                        let at = |a: u32| regs.ctx[((a - 0x28000) / 4) as usize];
                        target_errs.push(format!(
                            "refused {e} colour target slot {slot} (base {:#x} info {:#x} view {:#x} attrib2 {:#x} attrib3 {:#x})",
                            ((r(0) as u64) << 8) | ((at(0x28E40 + 4 * slot) as u64 & 0xFF) << 40),
                            r(0x10),
                            r(0xC),
                            at(0x28EC0 + 4 * slot),
                            at(0x28EE0 + 4 * slot)
                        ));
                    }
                }
            }
            match images.depth_target(&mut io, regs) {
                Ok(s) => {
                    if !items.iter().any(|i| i.base == s.base) {
                        let n = items.len() + 1;
                        items.push(Item { label: format!("D{n}"), base: s.base, format: s.format, level: 0, layer: 0, width: s.extent.width, height: s.extent.height, line: format!("D{n} {:#x} {:?} {}x{} depth target", s.base, s.format, s.extent.width, s.extent.height) });
                    }
                }
                Err(crate::gpu::native_frame::images::name::TARGET_UNBOUND) => {}
                Err(e) => target_errs.push(format!("refused {e} depth target")),
            }
        }
        target_errs.sort();
        target_errs.dedup();
        refused.extend(target_errs);
        for (words, at, uses) in &found.textures {
            let spec: Result<TextureSpec, &'static str> = texture_spec_with(words, true, Default::default());
            match images.texture(&mut io, words, false) {
                Ok(s) => {
                    let spec = spec.as_ref().unwrap();
                    let n = items.len() + 1;
                    if let Some(same) = items.iter().find(|i| i.base == s.base) {
                        let _ = writeln!(text, "T# of {:#x} {:?} {}x{} lv{} uses {uses} first {at:#x}: the same surface as tile {}", s.base, s.format, spec.t.width, spec.t.height, spec.levels, same.label);
                        continue;
                    }
                    let layout = match &spec.layout {
                        Ok(_) => "detile yes".to_string(),
                        Err(r) => format!("detile {}", r.name()),
                    };
                    items.push(Item {
                        label: format!("T{n}"),
                        base: s.base,
                        format: s.format,
                        level: spec.base_level,
                        layer: spec.base_layer,
                        width: s.extent.width,
                        height: s.extent.height,
                        line: format!(
                            "T{n} {:#x} {:?} {}x{} lv{} base_lv{} {} layers{} sw{} dst_sel {:#05x} {layout} uses {uses} first {at:#x}{}",
                            s.base,
                            s.format,
                            spec.t.width,
                            spec.t.height,
                            spec.levels,
                            spec.base_level,
                            match spec.dim {
                                Dim::D2 => "2d",
                                Dim::D2Array => "2d_array",
                                Dim::Cube => "cube",
                                Dim::CubeArray => "cube_array",
                                Dim::D3 => "3d",
                                Dim::D2Msaa => "2d_msaa",
                                Dim::D2MsaaArray => "2d_msaa_array",
                            },
                            spec.layers,
                            spec.t.sw_mode,
                            spec.t.dst_sel,
                            unread_field(words).map_or(String::new(), |(f, b)| format!(" (unread T# bit ignored here: {f} {b:#x}; the store refuses it)")),
                        ),
                    });
                }
                Err(e) => {
                    let extra = unread_field(words).map_or(String::new(), |(f, b)| format!(" ({f} {b:#x})"));
                    refused.push(format!("refused {e}{extra} T# {} uses {uses} first {at:#x}", words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" ")));
                }
            }
        }
    }
    rec.flush()?;
    images.release_staging();

    let _ = writeln!(text, "surfaces {} (textures {}, targets {}); refused {}", items.len(), found.textures.len() - refused.iter().filter(|r| r.contains("T#")).count(), found.target_keys.len(), refused.len());
    for r in &refused {
        let _ = writeln!(text, "{r}");
    }
    // Samplers: every S# of the draws through the native decode, on the device.
    let mut sampler_ok = 0;
    for (n, (s, uses)) in found.samplers.iter().enumerate() {
        match images.sampler_cmp(s, false) {
            Ok(_) => sampler_ok += 1,
            Err(e) => {
                let field = images.sampler_cache.last_sampler_field;
                // What the decode would say next if that one field were mapped (information for the owner; nothing is made from it).
                let next = if field == "trunc_coord" {
                    let mut m = *s;
                    m[0] &= !(1 << 27);
                    match images.sampler_cmp(&m, false) {
                        Ok(_) => " (with trunc_coord clear: would decode)".to_string(),
                        Err(e2) => format!(" (with trunc_coord clear: {e2} field {})", images.sampler_cache.last_sampler_field),
                    }
                } else {
                    String::new()
                };
                let _ = writeln!(text, "S{} refused {e} field {field} S# {:08x} {:08x} {:08x} {:08x} uses {uses}{next}", n + 1, s[0], s[1], s[2], s[3]);
            }
        }
    }
    let _ = writeln!(text, "samplers {} distinct, {sampler_ok} made, {} refused", found.samplers.len(), found.samplers.len() - sampler_ok);

    // Read every surface back from the card and lay the tiles out.
    let c = ctx();
    let rows = (items.len() as u32).div_ceil(COLUMNS).max(1);
    let (sheet_w, sheet_h) = (COLUMNS * (TILE + 4) + 4, rows * (TILE + 4) + 4);
    let mut sheet = vec![24u8; sheet_w as usize * sheet_h as usize * 4];
    for px in sheet.chunks_exact_mut(4) {
        px[3] = 255;
    }
    for (i, it) in items.iter().enumerate() {
        let (image, format, aspect) = images.image_at(it.base).ok_or("a surface is gone")?;
        let (w, h) = ((it.width).max(1), (it.height).max(1));
        let copy_aspect = if aspect.contains(vk::ImageAspectFlags::DEPTH) { vk::ImageAspectFlags::DEPTH } else { aspect };
        let width = format_table::aspect_bytes(format, copy_aspect).ok_or(crate::gpu::native_frame::images::name::IMAGE_GUEST_FORMAT)?;
        let block = format_table::color(format).map_or(
            format_table::Block { width: 1, height: 1, bytes: width },
            |c| c.block,
        );
        let size = block.area_bytes(w, h).ok_or(crate::gpu::native_frame::images::name::IMAGE_GUEST_FORMAT)?;
        let (buf, mem, ptr) = c.host_buffer(size, vk::BufferUsageFlags::TRANSFER_DST)?;
        rec.image_use(image, aspect, Use::TransferSrc);
        let region = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy_aspect, mip_level: it.level, base_array_layer: it.layer, layer_count: 1 })
            .image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
        unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[region]) };
        rec.flush()?;
        let raw = unsafe { std::slice::from_raw_parts(ptr, size as usize) }.to_vec();
        unsafe {
            c.device.destroy_buffer(buf, None);
            c.device.free_memory(mem, None);
        }
        let shown_format = match (copy_aspect, width, format) {
            (vk::ImageAspectFlags::DEPTH, 2, _) => vk::Format::D16_UNORM,
            (vk::ImageAspectFlags::DEPTH, 4, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) => vk::Format::R32_SFLOAT,
            (vk::ImageAspectFlags::STENCIL, 1, _) => vk::Format::R8_UINT,
            _ => format,
        };
        let rgba = to_rgba(shown_format, &raw, w, h);
        let note = if rgba.is_some() { "" } else { " (shown flat: format not decoded by the sheet)" };
        let _ = writeln!(text, "{}{note}", it.line);
        let tile = fit(&rgba.unwrap_or_else(|| flat(w, h)), w, h);
        let (cx, cy) = ((i as u32 % COLUMNS) * (TILE + 4) + 4, (i as u32 / COLUMNS) * (TILE + 4) + 4);
        blit(&mut sheet, sheet_w, &tile, cx, cy);
        let holed = holes.0.iter().any(|h| h.addr == it.base) || !images.start_holes(it.base).is_empty();
        if holed {
            border(&mut sheet, sheet_w, cx, cy, if holes.0.iter().any(|h| h.addr == it.base) { [255, 0, 255] } else { [255, 160, 0] });
        }
        digits(&mut sheet, sheet_w, cx + 2, cy + 2, &it.label);
    }
    for h in &holes.0 {
        let _ = writeln!(text, "{h}");
    }
    let mut start_holes = 0;
    for base in images.bases() {
        for h in images.start_holes(base) {
            start_holes += 1;
            let _ = writeln!(text, "{h} (target start contents: named when a draw reads the old contents)");
        }
    }
    let _ = writeln!(text, "holes {} named, {start_holes} target start holes kept on the surfaces", holes.0.len());
    let (png, txt, prev) = (out.join(format!("textures-{frame}.png")), out.join(format!("textures-{frame}.txt")), out.join(format!("textures-{frame}-prev.png")));
    if png.exists() {
        let _ = std::fs::remove_file(&prev);
        std::fs::rename(&png, &prev).map_err(|e| format!("{}: {e}", prev.display()))?;
    }
    std::fs::write(&png, crate::gpu::png::encode(sheet_w, sheet_h, &sheet)).map_err(|e| format!("{}: {e}", png.display()))?;
    std::fs::write(&txt, &text).map_err(|e| format!("{}: {e}", txt.display()))?;
    println!("frame {frame}: {} surfaces, {} refused, {} holes; wrote {} and {}", items.len(), refused.len(), holes.0.len(), png.display(), txt.display());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Pictures
// ---------------------------------------------------------------------------------------------

fn flat(w: u32, h: u32) -> Vec<u8> {
    [90u8, 90, 90, 255].repeat(w as usize * h as usize)
}

/// RGBA8 of a read back level, for the formats the sheet shows.
fn to_rgba(format: vk::Format, raw: &[u8], w: u32, h: u32) -> Option<Vec<u8>> {
    use vk::Format as F;
    match format {
        F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK => Some(bc_image(raw, w, h, 8, |b, out| bc1(b, out))),
        F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK => Some(bc_image(raw, w, h, 16, |b, out| {
            bc1(&b[8..], out);
            let a = bc4(&b[..8]);
            for (i, px) in out.iter_mut().enumerate() {
                px[3] = a[i];
            }
        })),
        F::BC4_UNORM_BLOCK => Some(bc_image(raw, w, h, 8, |b, out| {
            let r = bc4(b);
            for (i, px) in out.iter_mut().enumerate() {
                *px = [r[i], r[i], r[i], 255];
            }
        })),
        F::BC5_UNORM_BLOCK => Some(bc_image(raw, w, h, 16, |b, out| {
            let (r, g) = (bc4(&b[..8]), bc4(&b[8..]));
            for (i, px) in out.iter_mut().enumerate() {
                *px = [r[i], g[i], 0, 255];
            }
        })),
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK | F::BC4_SNORM_BLOCK | F::BC5_SNORM_BLOCK => None,
        F::R8G8_SRGB => Some(raw.chunks_exact(2).flat_map(|p| [p[0], p[1], 0, 255]).collect()),
        F::R8_SRGB => Some(raw.iter().flat_map(|&v| [v, v, v, 255]).collect()),
        F::R16_UNORM => Some(raw.chunks_exact(2).flat_map(|p| [p[1], p[1], p[1], 255]).collect()),
        F::D16_UNORM => Some(raw.chunks_exact(2).flat_map(|p| {
            let intensity = ((u32::from(u16::from_le_bytes([p[0], p[1]])) * 255 + 32767) / 65535) as u8;
            [intensity, intensity, intensity, 255]
        }).collect()),
        F::R16G16_UNORM => Some(raw.chunks_exact(4).flat_map(|p| [p[1], p[3], 0, 255]).collect()),
        F::R16G16B16A16_UNORM => Some(raw.chunks_exact(8).flat_map(|p| [p[1], p[3], p[5], p[7]]).collect()),
        F::B10G11R11_UFLOAT_PACK32 => Some(
            raw.chunks_exact(4)
                .flat_map(|p| {
                    let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                    let f = |bits: u32, mant: u32| {
                        let (e, m) = (bits >> mant, bits & ((1 << mant) - 1));
                        let x = if e == 0 { m as f32 / (1 << mant) as f32 * 2f32.powi(-14) } else if e == 31 { 1.0 } else { (1.0 + m as f32 / (1 << mant) as f32) * 2f32.powi(e as i32 - 15) };
                        (x.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
                    };
                    [f(v & 0x7FF, 6), f((v >> 11) & 0x7FF, 6), f((v >> 22) & 0x3FF, 5), 255]
                })
                .collect(),
        ),
        _ => crate::gpu::native_frame::images::tool_rgba8(format, raw).filter(|v| v.len() == w as usize * h as usize * 4),
    }
}

fn bc_image(raw: &[u8], w: u32, h: u32, block: usize, decode: impl Fn(&[u8], &mut [[u8; 4]; 16])) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * 4];
    let bw = w.div_ceil(4) as usize;
    for by in 0..h.div_ceil(4) as usize {
        for bx in 0..bw {
            let at = (by * bw + bx) * block;
            let Some(b) = raw.get(at..at + block) else { continue };
            let mut px = [[0u8; 4]; 16];
            decode(b, &mut px);
            for (i, p) in px.iter().enumerate() {
                let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                if x < w as usize && y < h as usize {
                    out[(y * w as usize + x) * 4..][..4].copy_from_slice(p);
                }
            }
        }
    }
    out
}

fn rgb565(v: u16) -> [u8; 3] {
    let (r, g, b) = ((v >> 11) as u32 & 31, (v >> 5) as u32 & 63, v as u32 & 31);
    [((r * 255 + 15) / 31) as u8, ((g * 255 + 31) / 63) as u8, ((b * 255 + 15) / 31) as u8]
}

fn bc1(b: &[u8], out: &mut [[u8; 4]; 16]) {
    let (c0, c1) = (u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]));
    let (p0, p1) = (rgb565(c0), rgb565(c1));
    let mix = |a: u8, b: u8, wa: u32, wb: u32, d: u32| ((a as u32 * wa + b as u32 * wb) / d) as u8;
    let pal: [[u8; 4]; 4] = if c0 > c1 {
        [[p0[0], p0[1], p0[2], 255], [p1[0], p1[1], p1[2], 255], [mix(p0[0], p1[0], 2, 1, 3), mix(p0[1], p1[1], 2, 1, 3), mix(p0[2], p1[2], 2, 1, 3), 255], [mix(p0[0], p1[0], 1, 2, 3), mix(p0[1], p1[1], 1, 2, 3), mix(p0[2], p1[2], 1, 2, 3), 255]]
    } else {
        [[p0[0], p0[1], p0[2], 255], [p1[0], p1[1], p1[2], 255], [mix(p0[0], p1[0], 1, 1, 2), mix(p0[1], p1[1], 1, 1, 2), mix(p0[2], p1[2], 1, 1, 2), 255], [0, 0, 0, 0]]
    };
    let bits = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
    for (i, px) in out.iter_mut().enumerate() {
        *px = pal[((bits >> (2 * i)) & 3) as usize];
    }
}

fn bc4(b: &[u8]) -> [u8; 16] {
    let (a0, a1) = (b[0] as u32, b[1] as u32);
    let pal: [u8; 8] = if a0 > a1 {
        [a0 as u8, a1 as u8, ((6 * a0 + a1) / 7) as u8, ((5 * a0 + 2 * a1) / 7) as u8, ((4 * a0 + 3 * a1) / 7) as u8, ((3 * a0 + 4 * a1) / 7) as u8, ((2 * a0 + 5 * a1) / 7) as u8, ((a0 + 6 * a1) / 7) as u8]
    } else {
        [a0 as u8, a1 as u8, ((4 * a0 + a1) / 5) as u8, ((3 * a0 + 2 * a1) / 5) as u8, ((2 * a0 + 3 * a1) / 5) as u8, ((a0 + 4 * a1) / 5) as u8, 0, 255]
    };
    let bits = u64::from_le_bytes([b[2], b[3], b[4], b[5], b[6], b[7], 0, 0]);
    let mut out = [0u8; 16];
    for (i, o) in out.iter_mut().enumerate() {
        *o = pal[((bits >> (3 * i)) & 7) as usize];
    }
    out
}

/// A picture scaled (box filter) to fit TILE x TILE, alpha over a checker, as a TILE x TILE tile.
fn fit(rgba: &[u8], w: u32, h: u32) -> Vec<u8> {
    let scale = (w as f32 / TILE as f32).max(h as f32 / TILE as f32).max(0.125);
    let (dw, dh) = (((w as f32 / scale) as u32).max(1), ((h as f32 / scale) as u32).max(1));
    let mut tile = vec![0u8; TILE as usize * TILE as usize * 4];
    for ty in 0..TILE {
        for tx in 0..TILE {
            let checker = if (tx / 8 + ty / 8) % 2 == 0 { 60u32 } else { 40 };
            let mut px = [checker, checker, checker];
            if tx < dw && ty < dh {
                let (x0, x1) = ((tx as u64 * w as u64 / dw as u64) as usize, (((tx + 1) as u64 * w as u64 / dw as u64) as usize).max((tx as u64 * w as u64 / dw as u64) as usize + 1));
                let (y0, y1) = ((ty as u64 * h as u64 / dh as u64) as usize, (((ty + 1) as u64 * h as u64 / dh as u64) as usize).max((ty as u64 * h as u64 / dh as u64) as usize + 1));
                let mut acc = [0u64; 4];
                let mut n = 0u64;
                for y in y0..y1.min(h as usize) {
                    for x in x0..x1.min(w as usize) {
                        let p = &rgba[(y * w as usize + x) * 4..][..4];
                        for k in 0..4 {
                            acc[k] += p[k] as u64;
                        }
                        n += 1;
                    }
                }
                if n > 0 {
                    let a = acc[3] as u32 / n as u32;
                    for k in 0..3 {
                        let c = (acc[k] / n) as u32;
                        px[k] = (c * a + px[k] * (255 - a)) / 255;
                    }
                }
            }
            let o = (ty as usize * TILE as usize + tx as usize) * 4;
            tile[o..o + 4].copy_from_slice(&[px[0] as u8, px[1] as u8, px[2] as u8, 255]);
        }
    }
    tile
}

/// A 3 px frame around a tile: magenta where the surface named holes, orange where only its start contents are unproven.
fn border(sheet: &mut [u8], sheet_w: u32, x: u32, y: u32, c: [u8; 3]) {
    for k in 0..3usize {
        for i in 0..TILE as usize {
            for (px, py) in [(i, k), (i, TILE as usize - 1 - k), (k, i), (TILE as usize - 1 - k, i)] {
                let o = ((y as usize + py) * sheet_w as usize + x as usize + px) * 4;
                sheet[o..o + 3].copy_from_slice(&c);
            }
        }
    }
}

fn blit(sheet: &mut [u8], sheet_w: u32, tile: &[u8], x: u32, y: u32) {
    for ty in 0..TILE as usize {
        let d = ((y as usize + ty) * sheet_w as usize + x as usize) * 4;
        sheet[d..d + TILE as usize * 4].copy_from_slice(&tile[ty * TILE as usize * 4..][..TILE as usize * 4]);
    }
}

/// 3x5 digits and the letters T, C, D, scaled 2x, white with a black shadow.
fn digits(sheet: &mut [u8], sheet_w: u32, x: u32, y: u32, text: &str) {
    const GLYPH: [(char, [u8; 5]); 13] = [
        ('0', [7, 5, 5, 5, 7]),
        ('1', [2, 6, 2, 2, 7]),
        ('2', [7, 1, 7, 4, 7]),
        ('3', [7, 1, 7, 1, 7]),
        ('4', [5, 5, 7, 1, 1]),
        ('5', [7, 4, 7, 1, 7]),
        ('6', [7, 4, 7, 5, 7]),
        ('7', [7, 1, 1, 1, 1]),
        ('8', [7, 5, 7, 5, 7]),
        ('9', [7, 5, 7, 1, 7]),
        ('T', [7, 2, 2, 2, 2]),
        ('C', [7, 4, 4, 4, 7]),
        ('D', [6, 5, 5, 5, 6]),
    ];
    let mut put = |px: i64, py: i64, v: u8| {
        if px >= 0 && py >= 0 && (px as u32) < sheet_w {
            let o = (py as usize * sheet_w as usize + px as usize) * 4;
            if o + 3 < sheet.len() {
                sheet[o..o + 3].fill(v);
            }
        }
    };
    for (n, ch) in text.chars().enumerate() {
        let Some((_, rows)) = GLYPH.iter().find(|(c, _)| *c == ch) else { continue };
        for (ry, row) in rows.iter().enumerate() {
            for rx in 0..3 {
                if row & (4 >> rx) != 0 {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let (px, py) = (x as i64 + (n as i64 * 4 + rx) * 2 + dx, y as i64 + ry as i64 * 2 + dy);
                            put(px + 1, py + 1, 0);
                            put(px, py, 255);
                        }
                    }
                }
            }
        }
    }
}
