//! `dsport --native-replay <save> --census [--a7 <folder>]`: what native needs to draw one saved frame (test tool).
//!
//! No game and no boot. The save's blocks are mapped into this process's guest range (the frame-start contents; the
//! reader's own writes are mirrored into them as the reader walks), the native reader walks every queue's commands on
//! the file host, and at each draw and dispatch the census hook reads the register file and runs the native stage decode
//! (`stagedecode::NativeStages`, the one the replay uses) over it and the mapped blocks. Registers the frame never wrote
//! are named `reg_not_in_frame` (the walk starts them at a marker value that no packet wrote; CLEAR_STATE and the
//! context pop are writes). Shader headers are found next to the code (as the game lays them out) and registered
//! with their sizes, as the game's own registration did before the save. A resource the resolver cannot reach or
//! whose bytes the save does not hold is a named hole.
//!
//! With `--a7 <folder>` (a folder holding `capture*` input folders and `store*` folders) each program pair is looked
//! up, read-only, by stage code hash in the capture manifests and program records, and in the store folders' built
//! pair files. Nothing is loaded into a device and nothing is written there.
//!
//! Output: `census-<i>.txt` (one block per draw and dispatch) and `census-<i>-groups.txt` (pass groups, dispatches by
//! program, programs, holes) in the out folder.

use super::detile::{NativeLayout, SurfaceDesc};
use super::effects::{FlipInfo, Host, LabelBook};
use super::file_host::{FileHost, Save};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::regs::Regs;
use super::trace;
use crate::gpu::desc::Tsharp;
use super::draw::StageMem;
use super::issue::seam::{Arena, BufRef, ImageStore, Io, Surface, hole};
use super::stagedecode::{self, NativeStage, NativeStages, Refuse};
use crate::gpu::desc::Resolved;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

/// What the walk's registers start as: a value no packet wrote.
pub(super) const UNSET: u32 = 0xDEAD_5E7F;

pub(super) const MAGIC: u32 = 0x3433_3231;

// ---------------------------------------------------------------------------------------------
// Guest memory from the save
// ---------------------------------------------------------------------------------------------

/// Maps the frame's blocks into the guest range and fills them. Returns (blocks, bytes, problems).
pub fn map_frame(save: &Save, frame: usize) -> Result<(u64, u64, Vec<String>), String> {
    crate::mem::reserve_guest_range().map_err(|e| format!("guest range: {e}"))?;
    crate::hle::kernel::time::init();
    let list = save.frame_blocks(frame)?;
    let mut blocks: Vec<(u64, u64)> = list.iter().map(|(&a, &h)| (a, h)).collect();
    blocks.sort();
    let mut problems = Vec::new();
    // Runs of adjacent blocks: (start, [(address, bytes)]).
    let mut runs: Vec<(u64, Vec<(u64, Arc<Vec<u8>>)>)> = Vec::new();
    let mut end = 0u64;
    for (addr, hash) in blocks {
        match save.raw_block(hash) {
            Ok(data) => {
                match runs.last_mut() {
                    Some(r) if end == addr => r.1.push((addr, data.clone())),
                    _ => runs.push((addr, vec![(addr, data.clone())])),
                }
                end = addr + data.len() as u64;
                // A short block ends its run.
                if data.len() as u64 != super::file_host::BLOCK_BYTES {
                    end = 0;
                }
            }
            Err((kind, why)) => problems.push(format!("{kind} {addr:#x} ({why})")),
        }
    }
    let (mut n, mut bytes) = (0u64, 0u64);
    for (start, parts) in runs {
        let size: u64 = parts.iter().map(|p| p.1.len() as u64).sum();
        let r = crate::mem::MEM.lock().map(start, size, crate::mem::VmaKind::Flexible, 3, 0, 0, "census");
        if let Err(e) = r {
            problems.push(format!("map_failed {start:#x}+{size:#x} ({e:?})"));
            continue;
        }
        for (a, data) in parts {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), a as *mut u8, data.len()) };
            n += 1;
            bytes += data.len() as u64;
        }
    }
    Ok((n, bytes, problems))
}

/// The file host, with the reader's memory writes mirrored into the mapped copy (where it is mapped).
pub(super) struct MirrorHost {
    pub(super) inner: Arc<FileHost>,
}

impl MirrorHost {
    pub(super) fn mirror(&self, a: u64, bytes: &[u8]) {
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
    fn pointer_extent(&self, base: u64, write: bool) -> Result<u64, &'static str> {
        self.inner.pointer_extent(base, write)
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
    fn note_clear_regs(&self, regs: Option<super::metaclear::ClearRegs>) {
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

// ---------------------------------------------------------------------------------------------
// Facts per command
// ---------------------------------------------------------------------------------------------

pub(super) struct CleanRegs(pub(super) Regs);

impl CleanRegs {
    pub(super) fn sh(&self, i: u32) -> u32 {
        self.0.sh.get(i as usize).copied().unwrap_or(0)
    }
    pub(super) fn ctx(&self, a: u32) -> u32 {
        a.checked_sub(0x28000).and_then(|o| self.0.ctx.get((o / 4) as usize)).copied().unwrap_or(0)
    }
}

/// What the native stage decode reads in a tool that opens no device: the frame's blocks as `map_frame` mapped them and the walk
/// has changed them (the CPU's view of memory, as the arena of the replay gives it), and no surface (a texture the stage samples
/// is a colour image from its T#, as in a replay that holds none). One reading of a descriptor word is the mapped word; a range
/// no block maps is `arena_gap`.
pub(super) struct MappedBlocks;

impl Arena for MappedBlocks {
    fn locate(&self, _r: super::compute::GuestRange) -> Result<BufRef, &'static str> {
        Err(hole::ARENA_GAP)
    }
    fn read(&self, r: super::compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if !crate::mem::readable(r.base, r.len) {
            return Err(hole::ARENA_GAP);
        }
        unsafe { std::ptr::copy_nonoverlapping(r.base as *const u8, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
    fn save_hole(&self, _r: super::compute::GuestRange) -> Option<&str> {
        None
    }
}

/// The census and the scan's view of the frame's memory when the save holds page versions (`cpuv-<i>.bin`): the same bytes as `MappedBlocks`
/// (the frame-start contents with the walk's writes), and for a page the CPU rewrote between reads (the one save hole kind that carries
/// versions, `cpu_rewrote_between_reads`) the word the submission of the command sees: the stage decode (`Guest::word`) takes a word of
/// such a page from the version and not from the frame-start bytes, which hold the page as its first reader saw it, as the replay's
/// arena does (`issue::arena::GpuArena`). A word of such a page the save holds no version of for the submission is the stage's refusal
/// `desc_not_proven` (as in the strict replay) and no longer a stale value. Other hole kinds are not read here (the scan counts what the
/// frame-start bytes hold there, as before; only the strict replay proves them).
/// Cost (test tool only, nothing on the frame path): one scan of the frame's `cpu_rewrote_between_reads` hole list and one binary search of
/// the version list per descriptor word the stage decode reads; the lists are the save's own, taken once per frame.
pub(super) struct VersionedBlocks {
    holes: Vec<(String, u64)>,
    vers: Vec<super::savefmt::CpuVer>,
    subs: HashMap<(u32, u64), u32>,
}

/// The save hole kind whose pages the save holds versions of.
const REWROTE: &str = "cpu_rewrote_between_reads";

impl VersionedBlocks {
    /// The frame's page versions, its holes of that kind and the submission numbering of its trace records.
    pub(super) fn of_frame(save: &Save, frame: usize, records: &[trace::Record]) -> Result<VersionedBlocks, String> {
        let holes = save.meta.holes.get(frame).cloned().unwrap_or_default();
        let vers = save.cpu_versions(frame)?.unwrap_or_default();
        Ok(VersionedBlocks::new(holes, vers, super::issue::arena::submission_map(records)))
    }

    /// `holes`: the frame's save holes; only the ones of the kind that carries versions are kept.
    pub(super) fn new(mut holes: Vec<(String, u64)>, vers: Vec<super::savefmt::CpuVer>, subs: HashMap<(u32, u64), u32>) -> VersionedBlocks {
        holes.retain(|(n, _)| n == REWROTE);
        VersionedBlocks { holes, vers, subs }
    }

    /// What the stage decode of the command `submit` of `queue` reads.
    pub(super) fn mem(&self, queue: u32, submit: u64) -> StageMem<'_> {
        StageMem { arena: self, images: &NoSurfaces, sub: self.submission(queue, submit), shaders: None }
    }
}

impl Arena for VersionedBlocks {
    fn locate(&self, r: super::compute::GuestRange) -> Result<BufRef, &'static str> {
        MappedBlocks.locate(r)
    }
    fn read(&self, r: super::compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        MappedBlocks.read(r, out)
    }
    fn save_hole(&self, r: super::compute::GuestRange) -> Option<&str> {
        super::issue::arena::save_hole_of(&self.holes, r)
    }
    fn save_hole_besides(&self, r: super::compute::GuestRange, kind: &str) -> Option<&str> {
        super::issue::arena::save_hole_besides_of(&self.holes, r, kind)
    }
    fn submission(&self, queue: u32, submit: u64) -> Option<u32> {
        self.subs.get(&(queue, submit)).copied()
    }
    fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
        super::issue::arena::cpu_word_of(&self.vers, sub, addr)
    }
    fn cpu_page(&self, sub: u32, page: u64) -> Option<(u32, &[u8])> {
        super::issue::arena::cpu_page_of(&self.vers, sub, page)
    }
}

/// No surface of the frame is held (a tool with no device).
pub(super) struct NoSurfaces;

impl ImageStore for NoSurfaces {
    fn texture(&mut self, _io: &mut Io<'_>, _t: &[u32; 8], _write: bool) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn color_target(&mut self, _io: &mut Io<'_>, _regs: &Regs, _slot: u32) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn depth_target(&mut self, _io: &mut Io<'_>, _regs: &Regs) -> Result<Surface, &'static str> {
        Err("image_unresolved")
    }
    fn sampler(&mut self, _s: &[u32; 4]) -> Result<ash::vk::Sampler, &'static str> {
        Err("sampler_unresolved")
    }
    fn written(&self, _base: u64) -> Option<Surface> {
        None
    }
}

/// The memory a tool's stage decode reads (`NativeStages::vertex_stage`, `pixel_stage`, `dispatch_stage`).
pub(super) const STAGE_MEM: StageMem<'static> = StageMem { arena: &MappedBlocks, images: &NoSurfaces, sub: None, shaders: None };

/// A refusal of the stage decode as a tool names it: the draw's name and the branch.
pub(super) fn refusal_text(r: Refuse) -> String {
    format!("{}:{}", r.name, r.detail)
}

pub(super) fn clean_copy(r: &Regs) -> CleanRegs {
    let mut c = r.clone();
    for v in c.ctx.iter_mut().chain(c.sh.iter_mut()).chain(c.uc.iter_mut()) {
        if *v == UNSET {
            *v = 0;
        }
    }
    CleanRegs(c)
}

fn raw_ctx(r: &Regs, a: u32) -> u32 {
    r.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ColorT {
    slot: u32,
    base: u64,
    width: u32,
    height: u32,
    format: u32,
    number_type: u32,
    sw_mode: u32,
    dcc: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct DepthT {
    base: u64,
    stencil_base: u64,
    width: u32,
    height: u32,
    z_info: u32,
    s_info: u32,
    htile: bool,
    /// DB_RENDER_CONTROL (0x28000) and DB_DEPTH_CONTROL (0x28800) at the command: what an HTILE-only draw does is in them.
    render_control: u32,
    depth_control: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
struct Targets {
    colors: Vec<ColorT>,
    depth: Option<DepthT>,
}

impl Targets {
    fn text(&self) -> String {
        let mut s = Vec::new();
        for c in &self.colors {
            let fmt = super::images::format_table::color_target(c.format, c.number_type, 0).map_or_else(|_| "unmapped".to_string(), |f| format!("{f:?}"));
            s.push(format!("color{} {:#x} {}x{} cbfmt {} nt {} ({fmt}) sw_mode {}{}", c.slot, c.base, c.width, c.height, c.format, c.number_type, c.sw_mode, if c.dcc { " dcc" } else { "" }));
        }
        if let Some(d) = &self.depth {
            s.push(format!(
                "depth {:#x} {}x{} DB_Z_INFO {:#x} (fmt {}, sw_mode bits 8:4 = {}, htile {}) DB_STENCIL_INFO {:#x} stencil_base {:#x} DB_RENDER_CONTROL {:#x} DB_DEPTH_CONTROL {:#x}",
                d.base,
                d.width,
                d.height,
                d.z_info,
                d.z_info & 3,
                (d.z_info >> 4) & 31,
                d.htile,
                d.s_info,
                d.stencil_base,
                d.render_control,
                d.depth_control
            ));
        }
        if s.is_empty() {
            "none".to_string()
        } else {
            s.join("; ")
        }
    }
}

fn targets_of(regs: &Regs) -> Targets {
    let ctx = |a: u32| raw_ctx(regs, a);
    let mask = ctx(0x28238);
    let mut t = Targets::default();
    for i in 0..8u32 {
        let info = ctx(0x28C70 + 0x3C * i);
        if info == UNSET || (info >> 2) & 0x1F == 0 || mask != UNSET && (mask >> (4 * i)) & 0xF == 0 {
            continue;
        }
        let clean = |a: u32| match ctx(a) {
            UNSET => 0,
            v => v,
        };
        let a2 = clean(0x28EC0 + 4 * i);
        let a3 = clean(0x28EE0 + 4 * i);
        t.colors.push(ColorT {
            slot: i,
            base: ((clean(0x28C60 + 0x3C * i) as u64) << 8) | ((clean(0x28E40 + 4 * i) as u64 & 0xFF) << 40),
            width: ((a2 >> 14) & 0x3FFF) + 1,
            height: (a2 & 0x3FFF) + 1,
            format: (info >> 2) & 0x1F,
            number_type: (info >> 8) & 7,
            sw_mode: (a3 >> 14) & 0x1F,
            dcc: info & (1 << 28) != 0,
        });
    }
    let clean = |a: u32| match ctx(a) {
        UNSET => 0,
        v => v,
    };
    let z = clean(0x28040);
    let s = clean(0x28044);
    if z & 3 != 0 || s & 1 != 0 {
        let size = clean(0x2801C);
        let stencil_base = ((clean(0x2804C) as u64) << 8) | ((clean(0x2806C) as u64 & 0xFF) << 40);
        let zbase = ((clean(0x28048) as u64) << 8) | ((clean(0x28068) as u64 & 0xFF) << 40);
        t.depth = Some(DepthT {
            base: if z & 3 != 0 { zbase } else { stencil_base },
            stencil_base: if s & 1 != 0 { stencil_base } else { 0 },
            width: (size & 0x3FFF) + 1,
            height: ((size >> 16) & 0x3FFF) + 1,
            z_info: z,
            s_info: s,
            htile: z & (1 << 29) != 0,
            render_control: clean(0x28000),
            depth_control: clean(0x28800),
        });
    }
    t
}

/// The registers a draw needs, by name, that no packet of the frame wrote (and no CLEAR_STATE reset).
fn draw_regs_not_in_frame(r: &Regs, t: &Targets) -> Vec<String> {
    let mut out = Vec::new();
    let sh = |i: u32| r.sh.get(i as usize).copied().unwrap_or(0) == UNSET;
    for (n, i) in [
        ("SPI_SHADER_PGM_LO_PS", 0x08),
        ("SPI_SHADER_PGM_HI_PS", 0x09),
        ("SPI_SHADER_PGM_RSRC1_PS", 0x0A),
        ("SPI_SHADER_PGM_RSRC2_PS", 0x0B),
        ("SPI_SHADER_PGM_LO_ES", 0xC8),
        ("SPI_SHADER_PGM_HI_ES", 0xC9),
        ("SPI_SHADER_PGM_RSRC1_GS", 0x8A),
        ("SPI_SHADER_PGM_RSRC2_GS", 0x8B),
    ] {
        if sh(i) {
            out.push(n.to_string());
        }
    }
    for (n, a) in [
        ("CB_TARGET_MASK", 0x28238),
        ("DB_Z_INFO", 0x28040),
        ("DB_STENCIL_INFO", 0x28044),
        ("DB_DEPTH_CONTROL", 0x28800),
        ("DB_SHADER_CONTROL", 0x2880C),
        ("SPI_SHADER_COL_FORMAT", 0x28714),
        ("SPI_PS_IN_CONTROL", 0x286D8),
        ("SPI_PS_INPUT_ADDR", 0x286D0),
        ("screen_scissor_tl_0x28030", 0x28030),
        ("vport0_scissor_tl_0x28250", 0x28250),
        ("viewport_xscale_0x2843C", 0x2843C),
    ] {
        if raw_ctx(r, a) == UNSET {
            out.push(n.to_string());
        }
    }
    let unset_info: Vec<String> = (0..8u32).filter(|i| raw_ctx(r, 0x28C70 + 0x3C * i) == UNSET).map(|i| i.to_string()).collect();
    if !unset_info.is_empty() {
        out.push(format!("CB_COLOR{{{}}}_INFO", unset_info.join(",")));
    }
    for c in &t.colors {
        let i = c.slot;
        for (n, a) in [("BASE", 0x28C60 + 0x3C * i), ("BASE_EXT", 0x28E40 + 4 * i), ("ATTRIB2", 0x28EC0 + 4 * i), ("ATTRIB3", 0x28EE0 + 4 * i)] {
            if raw_ctx(r, a) == UNSET {
                out.push(format!("CB_COLOR{i}_{n}"));
            }
        }
    }
    if let Some(_d) = &t.depth {
        for (n, a) in [("DB_Z_READ_BASE", 0x28048), ("DB_Z_READ_BASE_HI", 0x28068), ("DB_DEPTH_SIZE_XY", 0x2801C)] {
            if raw_ctx(r, a) == UNSET {
                out.push(n.to_string());
            }
        }
    }
    if r.uc.get(crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize).copied() == Some(UNSET) {
        out.push("VGT_INDEX_TYPE".to_string());
    }
    out
}

fn dispatch_regs_not_in_frame(r: &Regs) -> Vec<String> {
    let mut out = Vec::new();
    for (n, i) in [("COMPUTE_PGM_LO", 0x20C), ("COMPUTE_PGM_HI", 0x20D), ("COMPUTE_PGM_RSRC2", 0x213), ("COMPUTE_NUM_THREAD_X", 0x207), ("COMPUTE_NUM_THREAD_Y", 0x208), ("COMPUTE_NUM_THREAD_Z", 0x209)] {
        if r.sh.get(i as usize).copied().unwrap_or(0) == UNSET {
            out.push(n.to_string());
        }
    }
    let ud: Vec<String> = (0..16u32).filter(|i| r.sh.get((0x240 + i) as usize).copied().unwrap_or(0) == UNSET).map(|i| i.to_string()).collect();
    if !ud.is_empty() {
        out.push(format!("COMPUTE_USER_DATA_{{{}}}", ud.join(",")));
    }
    out
}

#[derive(Clone, Debug)]
struct Tex {
    index: usize,
    base: u64,
    format: u16,
    format_name: String,
    width: u32,
    height: u32,
    depth: u32,
    ty: u32,
    sw_mode: u32,
    levels: u32,
    written: bool,
    detile: String,
    state: String,
}

#[derive(Clone, Debug)]
struct Buf {
    index: usize,
    kind: &'static str,
    base: u64,
    bytes: u64,
    stride: u32,
    format: u32,
    written: bool,
    state: String,
    /// The V#'s four words as read (zero for a global pointer): the census counts RESOURCE_LEVEL from them.
    words: [u32; 4],
    /// `Vsharp::deferred`: the V# was left undecided and is named only if a lane runs an access through it (0: decided).
    deferred: u8,
}

#[derive(Clone, Debug, Default)]
struct StageFacts {
    name: &'static str,
    addr: u64,
    header: String,
    code_hash: u64,
    prepare_error: Option<String>,
    textures: Vec<Tex>,
    buffers: Vec<Buf>,
    samplers: usize,
    unread: Vec<(u64, u64)>,
    descriptor_words_read: usize,
    /// The program has an M0-relative VGPR access that can fall in the gap `[encoded, allocated)` of its allocation
    /// (`rdna::vgprs::gap_access`): the census row `vgpr_gap_access`.
    gap_access: bool,
}

struct Cmd {
    queue: String,
    index: u64,
    kind: &'static str,
    form: &'static str,
    at: u64,
    stages: Vec<StageFacts>,
    not_set: Vec<String>,
    /// The fields this command carries a nonzero value in that its decode takes without reading (`reg_field_no_effect:<name>`): the
    /// compute registers that size or pace waves, the pixel and NGG fields of `Rule::Counted`, the VGT registers of `ANY_COUNTED`.
    no_effect: Vec<&'static str>,
    targets: Targets,
    others: Vec<String>,
}

fn kind_of(opcode: u32) -> (&'static str, &'static str) {
    match opcode {
        op::DRAW_INDEX_2 => ("indexed", "DRAW_INDEX_2"),
        op::DRAW_INDEX_OFFSET_2 => ("indexed", "DRAW_INDEX_OFFSET_2"),
        op::DRAW_INDEX_AUTO => ("draw", "DRAW_INDEX_AUTO"),
        op::DRAW_INDEX_MULTI_AUTO => ("draw", "DRAW_INDEX_MULTI_AUTO"),
        op::DRAW_INDIRECT => ("indirect", "DRAW_INDIRECT"),
        op::DRAW_INDIRECT_MULTI => ("indirect", "DRAW_INDIRECT_MULTI"),
        op::DRAW_INDEX_INDIRECT => ("indirect", "DRAW_INDEX_INDIRECT"),
        op::DRAW_INDEX_INDIRECT_MULTI => ("indirect", "DRAW_INDEX_INDIRECT_MULTI"),
        op::DISPATCH_DIRECT => ("dispatch", "DISPATCH_DIRECT"),
        op::DISPATCH_INDIRECT => ("dispatch", "DISPATCH_INDIRECT"),
        _ => ("other", "other"),
    }
}

fn state_of(base: u64, len: u64, gpu_holes: &BTreeSet<u64>) -> String {
    let mut s = Vec::new();
    if base == 0 {
        return "null_base".into();
    }
    if len > 0 && !crate::mem::readable(base, len) {
        s.push("bytes_not_in_save".to_string());
    } else if len == 0 && !crate::mem::readable(base, 1) {
        s.push("base_not_in_save".to_string());
    }
    if gpu_holes.contains(&base) {
        s.push("gpu_image_contents".to_string());
    }
    if s.is_empty() {
        "in_save".into()
    } else {
        s.join("+")
    }
}

fn tex_of(index: usize, t: &Tsharp, written: bool, gpu_holes: &BTreeSet<u64>) -> Tex {
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else { (t.last_level + 1).max(1) };
    let slices = match t.ty {
        10..=13 | 15 => t.depth.max(1),
        _ => 1,
    };
    let desc = SurfaceDesc { sw_mode: t.sw_mode, format: t.format, width: t.width, height: t.height, levels, slices, linear_pitch: None };
    let detile = match if t.ty == 10 { NativeLayout::for_game_3d(&desc) } else { NativeLayout::for_game(&desc) } {
        Ok(_) => "yes".to_string(),
        Err(r) => r.name().to_string(),
    };
    let size = super::images::texture_bytes(&t.raw).ok().map(|range| range.len);
    let mut state = state_of(t.base, size.unwrap_or(0), gpu_holes);
    if size.is_none() {
        state = format!("texture_size_unknown+{state}");
    }
    Tex {
        index,
        base: t.base,
        format: t.format,
        format_name: rdna::format::gfx10(t.format).map_or("unmapped".to_string(), |f| f.name.to_string()),
        width: t.width,
        height: t.height,
        depth: t.depth,
        ty: t.ty,
        sw_mode: t.sw_mode,
        levels,
        written,
        detile,
        state,
    }
}

/// What the census reads of a decoded stage: its program, its plan's resource facts, the descriptors read and the ranges they came from.
struct Decoded {
    code_hash: u64,
    plan: Arc<rdna::analysis::Plan>,
    resources: Vec<Resolved>,
    reads: Vec<(u64, u64)>,
    /// `rdna::vgprs::gap_access` of the program under its own allocation.
    gap_access: bool,
}

impl Decoded {
    fn of_stage(s: &NativeStage) -> Decoded {
        let gap_access = s.tr.spec.vgprs.is_some_and(|a| rdna::vgprs::gap_access(&s.code.insts, a));
        Decoded { code_hash: s.code.hash, plan: s.tr.plan.clone(), resources: s.resources.clone(), reads: s.reads.clone(), gap_access }
    }
}

/// The wave size a dispatch packet asks for: its initiator's W32 bit (direct: `[x, y, z, initiator]`). None when the packet does not
/// say (an indirect one, or a short one), so the census counts the program under either size.
fn dispatch_wave64(opcode: u32, payload: &[u32]) -> Option<bool> {
    (opcode == op::DISPATCH_DIRECT && payload.len() >= 4).then(|| payload[3] & super::compute::INITIATOR_W32 == 0)
}

fn stage_facts(name: &'static str, addr: u64, header: String, prep: Result<Decoded, String>, gpu_holes: &BTreeSet<u64>) -> StageFacts {
    let mut f = StageFacts { name, addr, header, ..Default::default() };
    let p = match prep {
        Ok(p) => p,
        Err(e) => {
            f.prepare_error = Some(e);
            return f;
        }
    };
    f.code_hash = p.code_hash;
    f.gap_access = p.gap_access;
    // The stage decode refuses a range it cannot read (the stage then has `prepare_error`), so no stage carries an unread range.
    f.descriptor_words_read = p.reads.iter().map(|(_, n)| (*n / 4) as usize).sum();
    for (i, r) in p.resources.iter().enumerate() {
        let used = &p.plan.resources[i];
        let written = used.written;
        match r {
            Resolved::Buffer(v) => {
                let len = super::compute::buffer_range(v, used, false, false).ok().flatten();
                let base = if used.scalar { v.base & !3 } else { v.base };
                let bytes = len.unwrap_or(0);
                let state = len.map_or_else(|| "buffer_range_unknown".to_owned(), |bytes| state_of(base, bytes, gpu_holes));
                f.buffers.push(Buf { index: i, kind: "V#", base, bytes, stride: v.stride, format: v.format as u32, written, state, words: v.raw, deferred: v.deferred });
            }
            Resolved::Global(base, n) => {
                // A pointer no proof bounds: the bytes the game's GPU-visible mapping holding its base gives it (`ptrext`), row
                // `buffer_unbounded_map_extent` with the bound length; a base the rule refuses keeps `buffer_range_unknown` and the rule's name.
                let (bytes, state) = match n {
                    Some(bytes) => (*bytes, state_of(*base, *bytes, gpu_holes)),
                    None => match super::ptrext::live_map_extent(*base, written).map(|b| b.min(super::ptrext::SHADER_LEN_MAX)) {
                        Ok(bytes) => (bytes, format!("{} {}", super::ptrext::name::BUFFER_UNBOUNDED_MAP_EXTENT, state_of(*base, bytes, gpu_holes))),
                        Err(rule) => (0, format!("buffer_range_unknown {rule}")),
                    },
                };
                f.buffers.push(Buf { index: i, kind: "global", base: *base, bytes, stride: 0, format: 0, written, state, words: [0; 4], deferred: 0 });
            }
            Resolved::Image(t) => f.textures.push(tex_of(i, t, written, gpu_holes)),
            Resolved::ImageTable(e) => {
                for t in e.iter().flatten() {
                    f.textures.push(tex_of(i, t, written, gpu_holes));
                }
            }
            Resolved::Sampler(_) => f.samplers += 1,
        }
    }
    f
}

// ---------------------------------------------------------------------------------------------
// Shader headers
// ---------------------------------------------------------------------------------------------

/// The header laid out after the code at `code` (256-byte aligned, magic, size matching), and its registration.
/// The shader object's header laid out after the code at `code`: its address, its stage kind and the registration
/// it makes (`register_saved_shader`: the program's size, as the game's own registration gave it).
pub(super) fn locate_header(code: u64) -> Option<(u64, u8, Result<u64, &'static str>)> {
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
        let kind = unsafe { *((h + 0x5A) as *const u8) };
        return Some((h, kind, crate::hle::libs::agc::register_saved_shader(h, code)));
    }
    None
}

/// The user-data slot a vertex shader object's header says the draw's start instance goes in (None: it names none),
/// read from the saved, relocated header at `h`. The header's specials (the pointer at header+0x28, relocated by the
/// game's own shader creation before the save; its word 2 is 0x2d5) carry the draw modifier at +0x18: the slot is
/// bits 19..23 when `modifier & 0x14 == 4` (`store_id.rs` decodes the registered header the same way). A header that
/// does not lay out so is a named refusal, never a guess.
pub(super) fn header_instance_slot(h: u64) -> Result<Option<u8>, &'static str> {
    instance_slot_with(h, |a, out| {
        crate::mem::readable(a, out.len() as u64).then(|| unsafe { std::ptr::copy_nonoverlapping(a as *const u8, out.as_mut_ptr(), out.len()) })
    })
}

pub(super) fn instance_slot_with(h: u64, mut read: impl FnMut(u64, &mut [u8]) -> Option<()>) -> Result<Option<u8>, &'static str> {
    let mut pointer = [0u8; 8];
    read(h + 0x28, &mut pointer).ok_or("header_specials_unreadable")?;
    let specials = u64::from_le_bytes(pointer);
    if specials == 0 {
        return Err("header_specials_absent");
    }
    let mut block = [0u8; 0x20];
    read(specials, &mut block).ok_or("header_specials_unreadable")?;
    if u32::from_le_bytes(block[8..12].try_into().unwrap()) != 0x2d5 {
        return Err("header_specials_layout");
    }
    let modifier = u64::from_le_bytes(block[0x18..0x20].try_into().unwrap());
    Ok((modifier & 0x14 == 4).then_some(((modifier >> 19) & 31) as u8))
}

fn find_header(code: u64) -> String {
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
        let kind = unsafe { *((h + 0x5A) as *const u8) };
        return match crate::hle::libs::agc::register_saved_shader(h, code) {
            Ok(_) => format!("header {h:#x} stage_kind {kind} code_bytes {size:#x} registered"),
            Err(e) => format!("header {h:#x} stage_kind {kind} code_bytes {size:#x} register_refused_{e}"),
        };
    }
    "header_not_found".to_string()
}

// ---------------------------------------------------------------------------------------------
// The hook
// ---------------------------------------------------------------------------------------------

struct Census {
    /// The native stage decode (no device: `DeviceFacts::default()`), over the frame's mapped blocks (`STAGE_MEM`).
    stages: NativeStages,
    cmds: Vec<Cmd>,
    headers: HashMap<u64, String>,
    gpu_holes: BTreeSet<u64>,
    /// The frame's memory as the stage decode reads it, with the save's page versions (`VersionedBlocks`).
    mem: Arc<VersionedBlocks>,
}

impl Census {
    fn header(&mut self, addr: u64) -> String {
        self.headers.entry(addr).or_insert_with(|| find_header(addr)).clone()
    }

    fn on_command(&mut self, queue: &str, index: u64, c: &CommandCtx) {
        let (kind, form) = kind_of(c.opcode);
        let clean = clean_copy(c.regs);
        let versioned = self.mem.clone();
        let mem = versioned.mem(c.queue, c.submit);
        let mut cmd = Cmd { queue: queue.to_string(), index, kind, form, at: c.at, stages: Vec::new(), not_set: Vec::new(), no_effect: Vec::new(), targets: Targets::default(), others: Vec::new() };
        if kind == "dispatch" {
            cmd.not_set = dispatch_regs_not_in_frame(c.regs);
            cmd.no_effect = super::compute::wave_only_nonzero(&clean.0);
            let addr = stagedecode::compute_addr(&clean.0);
            if addr != 0 {
                let header = self.header(addr);
                let rsrc1 = clean.sh(super::compute::REG_RSRC1);
                let prep = self
                    .stages
                    .dispatch_stage(&clean.0, &mem)
                    .map(|d| {
                        // The compute allocation is the dispatch's wave size and its own RSRC1.VGPRS; without the size, either one counts.
                        let gap = |w64: bool| rdna::vgprs::gap_access(&d.code.insts, rdna::vgprs::Allocation::of_field(rsrc1, w64));
                        let gap_access = dispatch_wave64(c.opcode, c.payload).map_or_else(|| gap(true) || gap(false), gap);
                        Decoded { code_hash: d.code.hash, plan: d.plan, resources: d.resources, reads: d.reads, gap_access }
                    })
                    .map_err(refusal_text);
                cmd.stages.push(stage_facts("cs", addr, header, prep, &self.gpu_holes));
            }
        } else {
            cmd.targets = targets_of(c.regs);
            cmd.not_set = draw_regs_not_in_frame(c.regs, &cmd.targets);
            cmd.no_effect = stagedecode::counted_nonzero(&clean.0);
            cmd.no_effect.extend(super::draw::vgt::no_effect_nonzero(&clean.0));
            let es = stagedecode::vertex_addr(&clean.0);
            let ps = stagedecode::pixel_addr(&clean.0);
            if es != 0 {
                let header = self.header(es);
                let prep = self.stages.vertex_stage(&clean.0, &mem, None).map(|s| Decoded::of_stage(&s)).map_err(refusal_text);
                cmd.stages.push(stage_facts("es", es, header, prep, &self.gpu_holes));
            }
            if ps != 0 {
                let header = self.header(ps);
                let prep = self.stages.pixel_stage(&clean.0, &mem).map(|s| s.map(|s| Decoded::of_stage(&s)).ok_or_else(|| "no_pixel_program".to_string())).map_err(refusal_text).and_then(|r| r);
                cmd.stages.push(stage_facts("ps", ps, header, prep, &self.gpu_holes));
            }
            for (n, lo) in [("vs", 0x48u32), ("gs", 0x88), ("hs", 0x108), ("ls", 0x148)] {
                let a = ((clean.sh(lo) as u64) | ((clean.sh(lo + 1) as u64 & 0xFF) << 32)) << 8;
                if a != 0 {
                    cmd.others.push(format!("{n}={a:#x}"));
                }
            }
        }
        self.cmds.push(cmd);
    }
}

struct CensusHook {
    shared: Arc<Mutex<Census>>,
    queue: String,
    index: u64,
}

impl CommandHook for CensusHook {
    fn command(&mut self, c: &CommandCtx) {
        let shared = self.shared.clone();
        shared.lock().on_command(&self.queue, self.index, c);
        self.index += 1;
    }
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// Walks the frame's records (as `trace::replay_on` does) with the census hook on every reader.
/// `seeds`: the frame-start registers of each queue (save v2, `regs-<i>.bin`); a queue with none starts at `UNSET`.
fn walk(records: &[trace::Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), shared: &Arc<Mutex<Census>>, seeds: &[(u32, super::savefmt::RegSeed)]) {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = queue_name(r.queue);
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                rd.regs.ctx.fill(UNSET);
                rd.regs.sh.fill(UNSET);
                rd.regs.uc.fill(UNSET);
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(CensusHook { shared: shared.clone(), queue: name, index: 0 }));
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
// Store lookup (read-only)
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
pub struct StoreIndex {
    /// (capture folder name, pair).
    pairs: Vec<(String, crate::gpu::native_pass::direct::store::census::CapturePair)>,
    built: BTreeSet<u64>,
    notes: Vec<String>,
}

impl StoreIndex {
    pub fn load(a7: &Path) -> StoreIndex {
        use crate::gpu::native_pass::direct::store::census;
        let mut ix = StoreIndex::default();
        let mut dirs: Vec<PathBuf> = match std::fs::read_dir(a7) {
            Ok(rd) => rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect(),
            Err(e) => {
                ix.notes.push(format!("a7 folder unreadable: {e}"));
                return ix;
            }
        };
        dirs.sort();
        let (mut captures, mut stores) = (0, 0);
        for d in dirs {
            let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if name.starts_with("capture") {
                match census::capture_pairs(&d) {
                    Ok((pairs, unreadable)) => {
                        captures += 1;
                        if unreadable > 0 {
                            ix.notes.push(format!("{name}: {unreadable} manifest rows without a readable program record"));
                        }
                        for p in pairs {
                            ix.pairs.push((name.clone(), p));
                        }
                    }
                    Err(e) => ix.notes.push(format!("{name}: {e}")),
                }
            } else if name.starts_with("store") {
                stores += 1;
                ix.built.extend(census::built_pairs(&d));
            }
        }
        ix.notes.push(format!("index: {captures} capture folders, {} pairs, {stores} store folders, {} built pair ids", ix.pairs.len(), ix.built.len()));
        ix
    }

    /// The verdict for a program pair by stage code hash.
    fn verdict(&self, vs: u64, ps: Option<u64>) -> String {
        let exact: Vec<_> = self.pairs.iter().filter(|(_, p)| p.vs_code_hash == vs && p.ps_code_hash == ps).collect();
        if let Some((cap, p)) = exact.first() {
            let more = exact.len() - 1;
            return format!("in_capture {cap} pair {:016x} tags {} binaries_built {}{}", p.pair, p.tags, self.built.contains(&p.pair), if more > 0 { format!(" (+{more} more captures)") } else { String::new() });
        }
        let vs_only = self.pairs.iter().filter(|(_, p)| p.vs_code_hash == vs).count();
        let ps_only = ps.map_or(0, |ps| self.pairs.iter().filter(|(_, p)| p.ps_code_hash == Some(ps)).count());
        if vs_only + ps_only > 0 {
            return format!("store_miss (pair absent; vs in {vs_only} other pairs, ps in {ps_only} other pairs)");
        }
        "store_miss".to_string()
    }
}

// ---------------------------------------------------------------------------------------------
// The run and the text
// ---------------------------------------------------------------------------------------------

pub struct CensusRun {
    pub rows: String,
    pub groups: String,
}

pub fn run(save: &Arc<Save>, host: &Arc<FileHost>, frame: usize, a7: Option<&Path>) -> Result<CensusRun, String> {
    let t0 = std::time::Instant::now();
    let (blocks, bytes, problems) = map_frame(save, frame)?;
    let map_ms = t0.elapsed().as_secs_f64() * 1e3;
    let gpu_holes: BTreeSet<u64> = save.meta.holes[frame].iter().filter(|(n, _)| n == "gpu_image_contents").map(|(_, a)| *a).collect();
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let mem = Arc::new(VersionedBlocks::of_frame(save, frame, &records)?);
    let shared = Arc::new(Mutex::new(Census { stages: NativeStages::with_device(false, stagedecode::DeviceFacts::default()), cmds: Vec::new(), headers: HashMap::new(), gpu_holes, mem }));
    host.reset(frame)?;
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    // Save v2: each queue starts from the registers the old core had at the frame's start; NFSAVE1 starts at UNSET.
    let seeds = save.regs(frame)?;
    walk(&records, mirror, &move |a, w| h2.put(a, w), &shared, seeds.as_deref().unwrap_or(&[]));
    let census = Arc::try_unwrap(shared).map_err(|_| "census still shared".to_string())?.into_inner();
    let index = a7.map(StoreIndex::load);
    let mut head = format!("# census frame {frame} of {} (screen {}); {} blocks, {:.1} MiB mapped from the save in {map_ms:.0} ms\n", save.dir.display().to_string().rsplit(['/', '\\']).next().unwrap_or(""), save.meta.screen, blocks, bytes as f64 / 1048576.0);
    let _ = writeln!(head, "{}", save.converted_waits_text());
    match &seeds {
        Some(q) => {
            let _ = writeln!(head, "registers seeded from regs-{frame}.bin ({} queues); reg_not_in_frame = neither seeded nor written", q.len());
        }
        None => {
            let _ = writeln!(head, "hole {} (NFSAVE1: registers start unset)", super::file_host::HOLE_REGS_NOT_SAVED);
        }
    }
    for p in &problems {
        let _ = writeln!(head, "map_problem {p}");
    }
    if let Some(ix) = &index {
        for n in &ix.notes {
            let _ = writeln!(head, "store_note {n}");
        }
    }
    let rows = rows_text(&head, &census);
    let groups = groups_text(&head, &census, index.as_ref());
    Ok(CensusRun { rows, groups })
}

fn stage_line(s: &StageFacts) -> String {
    match &s.prepare_error {
        Some(e) => format!("  stage {} {:#x} {} prepare_failed: {e}", s.name, s.addr, s.header),
        None => format!(
            "  stage {} {:#x} code_hash {:016x} {} resources: {} textures {} buffers {} samplers; descriptor_words_read {}; resolver_unread {}",
            s.name,
            s.addr,
            s.code_hash,
            s.header,
            s.textures.len(),
            s.buffers.len(),
            s.samplers,
            s.descriptor_words_read,
            s.unread.len()
        ),
    }
}

fn rows_text(head: &str, c: &Census) -> String {
    let mut s = head.to_string();
    for cmd in &c.cmds {
        let _ = writeln!(s, "cmd {} #{} {} ({}) at {:#x}", cmd.queue, cmd.index, cmd.kind, cmd.form, cmd.at);
        for st in &cmd.stages {
            let _ = writeln!(s, "{}", stage_line(st));
            for (a, n) in &st.unread {
                let _ = writeln!(s, "    hole resolver_unread {a:#x} +{n:#x}");
            }
            for b in &st.buffers {
                let _ = writeln!(s, "    {} res{} {} {:#x} bytes {:#x} stride {} fmt {}{} [{}]", st.name, b.index, b.kind, b.base, b.bytes, b.stride, b.format, if b.written { " written" } else { "" }, b.state);
            }
            for t in &st.textures {
                let _ = writeln!(
                    s,
                    "    {} res{} T# {:#x} fmt {} {} {}x{}x{} ty {} sw_mode {} levels {}{} detile {} [{}]",
                    st.name, t.index, t.base, t.format, t.format_name, t.width, t.height, t.depth, t.ty, t.sw_mode, t.levels, if t.written { " written" } else { "" }, t.detile, t.state
                );
            }
        }
        if !cmd.others.is_empty() {
            let _ = writeln!(s, "  other_stage_programs {}", cmd.others.join(" "));
        }
        if cmd.kind != "dispatch" {
            let _ = writeln!(s, "  targets {}", cmd.targets.text());
        }
        if !cmd.no_effect.is_empty() {
            let _ = writeln!(s, "  reg_field_no_effect {}", cmd.no_effect.join(" "));
        }
        if !cmd.not_set.is_empty() {
            let _ = writeln!(s, "  reg_not_in_frame {}", cmd.not_set.join(" "));
        }
    }
    s
}

fn short(a: u64) -> String {
    format!("{a:#x}")
}

/// The V# RESOURCE_LEVEL census (desc-0149): the count of V# uses by value of word 3 bit 24, by name, and every use of 1 with its command,
/// stage, resource and words. The sources define 1 only (RDNA2 ISA Table 37 "Set to 1"; Mesa "must be 1"); 0 is accepted on the console's own
/// evidence (owner G352) and labelled so, never "handled". A use is one V# a stage of a draw or dispatch read (`Resolved::Buffer`); a V# a
/// shader wrote is resolved on the device and is not counted here. Test tool only: no cost on the frame path.
/// The rows `reg_field_no_effect:<field> <commands>`: how many commands carry a nonzero value in a field the decode takes without reading it
/// (a field that only sizes, places or paces waves, the legacy grouper and enhancement registers, the registers the command processor writes
/// itself). One row per field that occurs; `none` when no command carries one.
fn no_effect_census(cmds: &[Cmd]) -> String {
    let mut by: BTreeMap<&'static str, usize> = BTreeMap::new();
    for m in cmds {
        for n in &m.no_effect {
            *by.entry(n).or_default() += 1;
        }
    }
    let mut s = String::new();
    if by.is_empty() {
        let _ = writeln!(s, "reg_field_no_effect: none");
    }
    for (n, k) in &by {
        let _ = writeln!(s, "reg_field_no_effect:{n} {k}");
    }
    s
}

fn vsharp_level_census(c: &Census) -> String {
    let mut by: [(u64, BTreeSet<[u32; 4]>, BTreeSet<u64>); 2] = Default::default();
    let mut ones = Vec::new();
    let mut other_bits = 0u64;
    // covdesc2v2 (plan R6): the V# uses that are swizzled (word 1 bit 31) or add the thread id (word 3 bit 23), and the stages that still name
    // `buffer_swizzled_addressing` (a stage with no address block: expected 0, every native stage with a buffer has one, `stagedecode::addressable`).
    let (mut swizzled, mut unaddressed) = (0u64, 0u64);
    // covdesc2v2 (COVDESC-0041 and 0045): the V# uses left undecided because no source gives them a result (TYPE, an unlisted bit, a FORMAT no source
    // names), by field: named only if a lane runs an access through them. A V# read by a scalar load is decided by nothing of the three (ISA 7.2.1).
    let mut undecided = [0u64; 4];
    for m in &c.cmds {
        for st in &m.stages {
            if st.prepare_error.as_deref().is_some_and(|e| e.contains(super::fmtbuf::refusal::SWIZZLED_ADDRESSING)) {
                unaddressed += 1;
            }
            for b in st.buffers.iter().filter(|b| b.kind == "V#") {
                swizzled += u64::from(b.words[1] >> 31 != 0 || (b.words[3] >> 23) & 1 != 0);
                undecided[usize::from(b.deferred.min(3))] += 1;
                let level = ((b.words[3] >> 24) & 1) as usize;
                by[level].0 += 1;
                by[level].1.insert(b.words);
                by[level].2.insert(m.index);
                if level == 1 {
                    ones.push(format!("    use of 1: cmd #{} ({} {}) stage {} resource {} base {:#x} words {:08x} {:08x} {:08x} {:08x}", m.index, m.queue, m.form, st.name, b.index, b.base, b.words[0], b.words[1], b.words[2], b.words[3]));
                }
                if b.words[3] & crate::gpu::desc::V_UNMAPPED_WORD3 != 0 || b.words[3] >> 30 != 0 {
                    other_bits += 1;
                }
            }
        }
    }
    let mut s = String::from("V# RESOURCE_LEVEL census (desc-0149; word 3 bit 24; ISA Table 37 defines 1 only; value 0 accepted on console evidence, owner G352, never \"handled\")\n");
    for (v, (uses, words, cmds)) in by.iter().enumerate() {
        let _ = writeln!(s, "    vsharp_resource_level_{v}: {uses} uses in {} commands, {} distinct descriptors", cmds.len(), words.len());
    }
    for l in ones {
        s.push_str(&l);
        s.push('\n');
    }
    let _ = writeln!(s, "    V# uses with TYPE or an unlisted bit set (buffer_type_not_buffer, buffer_words_unmapped): {other_bits}");
    let _ = writeln!(s, "    vsharp_swizzled_or_add_tid_uses: {swizzled}");
    let _ = writeln!(s, "    vsharp_undecided_type_uses (named only if executed, covdesc2v2): {}", undecided[1]);
    let _ = writeln!(s, "    vsharp_undecided_words_uses (named only if executed, covdesc2v2): {}", undecided[2]);
    let _ = writeln!(s, "    vsharp_undecided_format_uses (named only if executed, covdesc2v2): {}", undecided[3]);
    let _ = writeln!(s, "    swizzled_without_address_block (stages naming buffer_swizzled_addressing, expected 0): {unaddressed}");
    s
}

fn groups_text(head: &str, c: &Census, index: Option<&StoreIndex>) -> String {
    let mut s = head.to_string();
    // Programs (pairs) in order of first use, for graphics.
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    let mut hashes: HashMap<u64, u64> = HashMap::new();
    let mut headers: HashMap<u64, String> = HashMap::new();
    for cmd in &c.cmds {
        for st in &cmd.stages {
            if st.prepare_error.is_none() {
                hashes.insert(st.addr, st.code_hash);
            }
            headers.insert(st.addr, st.header.clone());
        }
        if cmd.kind != "dispatch" {
            let es = cmd.stages.iter().find(|x| x.name == "es").map_or(0, |x| x.addr);
            let ps = cmd.stages.iter().find(|x| x.name == "ps").map_or(0, |x| x.addr);
            if !pairs.contains(&(es, ps)) {
                pairs.push((es, ps));
            }
        }
    }
    let verdict = |es: u64, ps: u64| -> String {
        let Some(ix) = index else { return "store_lookup_not_asked".to_string() };
        match (hashes.get(&es), if ps == 0 { None } else { hashes.get(&ps) }) {
            (Some(&v), None) if ps == 0 => ix.verdict(v, None),
            (Some(&v), Some(&p)) => ix.verdict(v, Some(p)),
            _ => "stage_not_prepared (no code hash)".to_string(),
        }
    };
    // The census row `vgpr_gap_access`: distinct programs (stage address and code hash) with an M0-relative VGPR access that can fall in
    // `[encoded, allocated)`. All 0 where no program has a relative access.
    let gap: BTreeSet<(u64, u64)> = c.cmds.iter().flat_map(|m| m.stages.iter()).filter(|st| st.gap_access).map(|st| (st.addr, st.code_hash)).collect();
    let _ = writeln!(s, "vgpr_gap_access {}", gap.len());
    let _ = writeln!(s, "programs (graphics pairs, first use order)");
    for (i, (es, ps)) in pairs.iter().enumerate() {
        let draws = c.cmds.iter().filter(|m| m.kind != "dispatch" && m.stages.iter().find(|x| x.name == "es").map_or(0, |x| x.addr) == *es && m.stages.iter().find(|x| x.name == "ps").map_or(0, |x| x.addr) == *ps).count();
        let _ = writeln!(s, "P{i} es {} ({:016x}) ps {} ({:016x}) draws {draws}: {}", short(*es), hashes.get(es).copied().unwrap_or(0), short(*ps), hashes.get(ps).copied().unwrap_or(0), verdict(*es, *ps));
        let _ = writeln!(s, "    es {} | ps {}", headers.get(es).cloned().unwrap_or_default(), headers.get(ps).cloned().unwrap_or_default());
    }
    // Pass groups: consecutive gfx draws with the same targets.
    let _ = writeln!(s, "pass groups (consecutive gfx draws with the same targets)");
    let mut gi = 0;
    let mut i = 0;
    let draws: Vec<&Cmd> = c.cmds.iter().filter(|m| m.queue == "gfx" && m.kind != "dispatch").collect();
    while i < draws.len() {
        let mut j = i;
        while j < draws.len() && draws[j].targets == draws[i].targets {
            j += 1;
        }
        let g = &draws[i..j];
        let mut progs: BTreeMap<usize, usize> = BTreeMap::new();
        let mut tex: BTreeMap<(u64, u16, u32, bool), (Tex, usize)> = BTreeMap::new();
        let mut bufs: BTreeSet<(u64, &'static str, String)> = BTreeSet::new();
        let mut holes: BTreeMap<String, usize> = BTreeMap::new();
        let mut unset: BTreeMap<String, usize> = BTreeMap::new();
        let mut written_tex = BTreeSet::new();
        for m in g {
            let es = m.stages.iter().find(|x| x.name == "es").map_or(0, |x| x.addr);
            let ps = m.stages.iter().find(|x| x.name == "ps").map_or(0, |x| x.addr);
            *progs.entry(pairs.iter().position(|p| *p == (es, ps)).unwrap_or(0)).or_default() += 1;
            for st in &m.stages {
                if let Some(e) = &st.prepare_error {
                    *holes.entry(format!("stage_prepare_failed({})", e.chars().take(60).collect::<String>())).or_default() += 1;
                }
                for _ in &st.unread {
                    *holes.entry("resolver_unread".to_string()).or_default() += 1;
                }
                for t in &st.textures {
                    let e = tex.entry((t.base, t.format, t.sw_mode, t.written)).or_insert((t.clone(), 0));
                    e.1 += 1;
                    if t.state != "in_save" {
                        *holes.entry(format!("texture {}", t.state)).or_default() += 1;
                    }
                    if t.written {
                        written_tex.insert(t.base);
                    }
                }
                for b in &st.buffers {
                    bufs.insert((b.base, b.kind, b.state.clone()));
                    if b.state != "in_save" {
                        *holes.entry(format!("buffer {}", b.state)).or_default() += 1;
                    }
                }
            }
            for n in &m.not_set {
                *unset.entry(n.clone()).or_default() += 1;
            }
        }
        let _ = writeln!(s, "G{gi}: draws {} (cmds #{}..#{}) targets: {}", g.len(), g[0].index, g[g.len() - 1].index, g[0].targets.text());
        let plist: Vec<String> = progs.iter().map(|(p, n)| format!("P{p}x{n}")).collect();
        let _ = writeln!(s, "    programs {}", plist.join(" "));
        let tl: Vec<String> = tex.values().map(|(t, n)| format!("{:#x} {} {}x{} sw{} lv{} detile={}{} x{n}", t.base, t.format_name, t.width, t.height, t.sw_mode, t.levels, t.detile, if t.state == "in_save" { String::new() } else { format!(" [{}]", t.state) })).collect();
        let _ = writeln!(s, "    textures {}: {}", tex.len(), tl.join("; "));
        let _ = writeln!(s, "    buffers {} distinct", bufs.len());
        let hl: Vec<String> = holes.iter().map(|(h, n)| format!("{h} x{n}")).collect();
        let _ = writeln!(s, "    holes: {}", if hl.is_empty() { "none".to_string() } else { hl.join("; ") });
        let ul: Vec<String> = unset.iter().map(|(h, n)| format!("{h} x{n}")).collect();
        let _ = writeln!(s, "    reg_not_in_frame: {}", if ul.is_empty() { "none".to_string() } else { ul.join("; ") });
        i = j;
        gi += 1;
    }
    // Dispatches by program.
    let _ = writeln!(s, "dispatches by program (all queues)");
    let mut by: BTreeMap<u64, Vec<&Cmd>> = BTreeMap::new();
    let mut none: Vec<&Cmd> = Vec::new();
    for m in c.cmds.iter().filter(|m| m.kind == "dispatch") {
        match m.stages.first() {
            Some(st) => by.entry(st.addr).or_default().push(m),
            None => none.push(m),
        }
    }
    for (addr, ms) in &by {
        let st = ms[0].stages.first().unwrap();
        let mut queues: BTreeMap<&str, usize> = BTreeMap::new();
        let mut writes: BTreeSet<String> = BTreeSet::new();
        let mut holes: BTreeMap<String, usize> = BTreeMap::new();
        let mut unset: BTreeSet<String> = BTreeSet::new();
        for m in ms {
            *queues.entry(m.queue.as_str()).or_default() += 1;
            for st in &m.stages {
                if let Some(e) = &st.prepare_error {
                    *holes.entry(format!("stage_prepare_failed({})", e.chars().take(60).collect::<String>())).or_default() += 1;
                }
                for t in st.textures.iter().filter(|t| t.written) {
                    writes.insert(format!("image {:#x} {} {}x{} [{}]", t.base, t.format_name, t.width, t.height, t.state));
                }
                for b in st.buffers.iter().filter(|b| b.written) {
                    writes.insert(format!("{} {:#x} +{:#x} [{}]", b.kind, b.base, b.bytes, b.state));
                }
                for t in &st.textures {
                    if t.state != "in_save" {
                        *holes.entry(format!("texture {}", t.state)).or_default() += 1;
                    }
                }
                for b in &st.buffers {
                    if b.state != "in_save" {
                        *holes.entry(format!("buffer {}", b.state)).or_default() += 1;
                    }
                }
                for _ in &st.unread {
                    *holes.entry("resolver_unread".to_string()).or_default() += 1;
                }
            }
            unset.extend(m.not_set.iter().cloned());
        }
        let q: Vec<String> = queues.iter().map(|(q, n)| format!("{q}x{n}")).collect();
        let verdict = match index {
            None => "store_lookup_not_asked".to_string(),
            Some(_) => "compute_no_native_form (the store admits stage kinds 1 and 2 only: capture.rs draw_stage; recipe_unsupported_mode)".to_string(),
        };
        let _ = writeln!(s, "C {addr:#x} ({:016x}) dispatches {} [{}]: {verdict}; {}", st.code_hash, ms.len(), q.join(" "), st.header);
        let w: Vec<String> = writes.into_iter().take(6).collect();
        let _ = writeln!(s, "    writes: {}", if w.is_empty() { "none seen".to_string() } else { w.join("; ") });
        let hl: Vec<String> = holes.iter().map(|(h, n)| format!("{h} x{n}")).collect();
        let _ = writeln!(s, "    holes: {}; reg_not_in_frame: {}", if hl.is_empty() { "none".to_string() } else { hl.join("; ") }, if unset.is_empty() { "none".to_string() } else { unset.into_iter().collect::<Vec<_>>().join(" ") });
    }
    if !none.is_empty() {
        let _ = writeln!(s, "dispatches with COMPUTE_PGM zero or unset: {}", none.len());
    }
    s.push_str(&vsharp_level_census(c));
    s.push_str(&no_effect_census(&c.cmds));
    // Totals.
    let total = |k: &str| c.cmds.iter().filter(|m| m.kind == k).count();
    let _ = writeln!(s, "totals: draws {} (gfx {}), dispatches {} (gfx {}), indirect draws {}", c.cmds.iter().filter(|m| m.kind != "dispatch").count(), draws.len(), total("dispatch"), c.cmds.iter().filter(|m| m.kind == "dispatch" && m.queue == "gfx").count(), total("indirect"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::Space;

    fn unset_regs() -> Regs {
        let mut r = Regs::new();
        r.ctx.fill(UNSET);
        r.sh.fill(UNSET);
        r.uc.fill(UNSET);
        r
    }

    /// A header at 0x1000 whose specials pointer (+0x28) points at 0x2000: word 2 `word2`, modifier `modifier`.
    fn fake_header(word2: u32, modifier: u64) -> impl FnMut(u64, &mut [u8]) -> Option<()> {
        move |a, out| {
            let mut mem = vec![0u8; 0x3000];
            mem[0x1028..0x1030].copy_from_slice(&0x2000u64.to_le_bytes());
            mem[0x2008..0x200c].copy_from_slice(&word2.to_le_bytes());
            mem[0x2018..0x2020].copy_from_slice(&modifier.to_le_bytes());
            let a = a as usize;
            out.copy_from_slice(mem.get(a..a + out.len())?);
            Some(())
        }
    }

    #[test]
    fn the_header_names_the_instance_slot_the_game_gave() {
        // The measured modifier of every indirect vertex stage: slot 2.
        assert_eq!(instance_slot_with(0x1000, fake_header(0x2d5, 0x4010_0004)), Ok(Some(2)));
        assert_eq!(instance_slot_with(0x1000, fake_header(0x2d5, 0x4000_0004 | 7 << 19)), Ok(Some(7)));
        // No instance-offset flag, or a different flag pattern: no slot.
        assert_eq!(instance_slot_with(0x1000, fake_header(0x2d5, 0x4000_0000)), Ok(None));
        assert_eq!(instance_slot_with(0x1000, fake_header(0x2d5, 0x4010_0014)), Ok(None));
        // A header that does not lay out is named, not read as "none".
        assert_eq!(instance_slot_with(0x1000, fake_header(0x2d6, 0x4010_0004)), Err("header_specials_layout"));
        assert_eq!(instance_slot_with(0x5000, fake_header(0x2d5, 0x4010_0004)), Err("header_specials_unreadable"));
        let zero = |a: u64, out: &mut [u8]| -> Option<()> { let _ = a; out.fill(0); Some(()) };
        assert_eq!(instance_slot_with(0x1000, zero), Err("header_specials_absent"));
    }

    #[test]
    fn color_target_and_unset_names() {
        let mut r = unset_regs();
        // Slot 1: RGBA16 float (cb format 12, number type 7), 1920x1080, sw_mode 27, bound; slot 0 never set.
        r.set(Space::Ctx, (0x28C60 + 0x3C - 0x28000) / 4, 0x10_0000);
        r.set(Space::Ctx, (0x28E44 - 0x28000) / 4, 0x10);
        r.set(Space::Ctx, (0x28C70 + 0x3C - 0x28000) / 4, (12 << 2) | (7 << 8));
        r.set(Space::Ctx, (0x28EC4 - 0x28000) / 4, (1919 << 14) | 1079);
        r.set(Space::Ctx, (0x28EE4 - 0x28000) / 4, 27 << 14);
        r.set(Space::Ctx, (0x28238 - 0x28000) / 4, 0xF0);
        let t = targets_of(&r);
        assert_eq!(t.colors.len(), 1);
        let c = &t.colors[0];
        assert_eq!((c.slot, c.base, c.width, c.height, c.format, c.number_type, c.sw_mode), (1, (0x10_0000u64 << 8) | (0x10u64 << 40), 1920, 1080, 12, 7, 27));
        assert!(t.depth.is_none());
        let names = draw_regs_not_in_frame(&r, &t);
        assert!(names.contains(&"SPI_SHADER_PGM_LO_PS".to_string()));
        assert!(names.contains(&"CB_COLOR{0,2,3,4,5,6,7}_INFO".to_string()));
        assert!(!names.iter().any(|n| n.starts_with("CB_COLOR1_")));
        assert!(!names.contains(&"CB_TARGET_MASK".to_string()));
        // A register the frame wrote, even with zero, is not named; the clean copy reads unset registers as zero.
        r.set(Space::Sh, 0x08, 0);
        assert!(!draw_regs_not_in_frame(&r, &t).contains(&"SPI_SHADER_PGM_LO_PS".to_string()));
        assert_eq!(clean_copy(&r).sh(0x09), 0);
    }

    /// The wave size of a dispatch packet for the census row `vgpr_gap_access`: a direct packet's initiator W32 bit; any other packet does not say.
    #[test]
    fn a_dispatch_packets_wave_size_comes_from_its_initiator() {
        use crate::gpu::native_frame::compute::INITIATOR_W32;
        assert_eq!(dispatch_wave64(op::DISPATCH_DIRECT, &[1, 1, 1, 0]), Some(true));
        assert_eq!(dispatch_wave64(op::DISPATCH_DIRECT, &[1, 1, 1, INITIATOR_W32 | 1]), Some(false));
        assert_eq!(dispatch_wave64(op::DISPATCH_DIRECT, &[1, 1, 1]), None);
        assert_eq!(dispatch_wave64(op::DISPATCH_INDIRECT, &[0, 0, INITIATOR_W32]), None);
    }

    #[test]
    fn the_no_effect_rows_count_commands_by_field_and_say_none_when_no_command_carries_one() {
        let cmd = |no_effect: Vec<&'static str>| Cmd { queue: "gfx".into(), index: 0, kind: "draw", form: "DRAW_INDEX_AUTO", at: 0, stages: Vec::new(), not_set: Vec::new(), no_effect, targets: Targets::default(), others: Vec::new() };
        assert_eq!(no_effect_census(&[cmd(vec![]), cmd(vec![])]), "reg_field_no_effect: none
");
        let rows = no_effect_census(&[cmd(vec!["VGT_ENHANCE"]), cmd(vec![]), cmd(vec!["VGT_ENHANCE", "SPI_PS_IN_CONTROL.LATE_PC_DEALLOC"])]);
        assert_eq!(rows, "reg_field_no_effect:SPI_PS_IN_CONTROL.LATE_PC_DEALLOC 1
reg_field_no_effect:VGT_ENHANCE 2
");
    }

    #[test]
    fn the_registers_the_saves_write_count_no_no_effect_field_and_a_made_up_value_counts_by_name() {
        // Where it must change nothing: a register file of zeros counts nothing in any of the three tables.
        let r = Regs::new();
        assert!(super::super::compute::wave_only_nonzero(&r).is_empty());
        assert!(stagedecode::counted_nonzero(&r).is_empty());
        assert!(super::super::draw::vgt::no_effect_nonzero(&r).is_empty());
        let mut r = Regs::new();
        r.set(crate::gpu::native_frame::regs::Space::Sh, 0x20A, 1);
        assert_eq!(super::super::compute::wave_only_nonzero(&r), vec!["COMPUTE_PIPELINESTAT_ENABLE.PIPELINESTAT_ENABLE"]);
    }

    #[test]
    fn command_kinds() {
        assert_eq!(kind_of(op::DRAW_INDEX_AUTO).0, "draw");
        assert_eq!(kind_of(op::DRAW_INDEX_2).0, "indexed");
        assert_eq!(kind_of(op::DRAW_INDEX_INDIRECT_MULTI).0, "indirect");
        assert_eq!(kind_of(op::DISPATCH_INDIRECT).0, "dispatch");
    }

    #[test]
    fn detile_verdict_names_the_refusal() {
        let none = BTreeSet::new();
        let mut t = Tsharp::decode(&[0, 0, 0, 0, 0, 0, 0, 0]);
        t.format = 0xFFFF;
        t.sw_mode = 27;
        assert_eq!(tex_of(0, &t, false, &none).detile, "detile_format_unmapped");
    }

    /// A made-up page the CPU rewrote between two submissions (holes name it `cpu_rewrote_between_reads`, `cpuv` holds its two versions): the scan's
    /// stage decode reads a V# on it as the version of the command's own submission, not as the frame-start bytes (the fault the census had: it saw
    /// the first version only, a V# with TYPE 3, in a submission that sees TYPE 0), and a submission no version covers is `desc_not_proven`; a page
    /// the save names no hole for is read from memory (here unmapped: `arena_gap`), and a hole of another kind is not read as a version.
    #[test]
    fn the_scan_reads_a_versioned_page_as_the_commands_submission_sees_it() {
        use crate::gpu::native_frame::compute::{GuestRange, refusal};
        use crate::gpu::native_frame::guest::Guest;
        use crate::gpu::native_frame::issue::arena::RangeSet;
        use crate::gpu::native_frame::savefmt::CpuVer;
        let page = 0x7000_1000u64;
        let at = page + 0x10;
        let mut v0 = vec![0u8; 4096];
        let mut v1 = vec![0u8; 4096];
        // Version 0 (submission 0): a V# with TYPE 3 (word 3 bits 31:30) and the unlisted bit 25; version 1 (submission 1): the V# the game meant.
        for (k, w) in [0x1000u32, 0x2000_0000 >> 8, 64, 0xC200_0FAC].iter().enumerate() {
            v0[0x10 + 4 * k..0x14 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        for (k, w) in [0x1000u32, 0x2000_0000 >> 8, 64, 0x0100_0FAC].iter().enumerate() {
            v1[0x10 + 4 * k..0x14 + 4 * k].copy_from_slice(&w.to_le_bytes());
        }
        let vers = vec![CpuVer { page, first_sub: 0, last_sub: 0, bytes: v0 }, CpuVer { page, first_sub: 1, last_sub: 1, bytes: v1 }];
        let subs: HashMap<(u32, u64), u32> = [((crate::gpu::GFX, 1), 0), ((crate::gpu::GFX, 2), 1), ((crate::gpu::GFX, 3), 2)].into_iter().collect();
        let blocks = VersionedBlocks::new(vec![("cpu_rewrote_between_reads".into(), page), ("gpu_image_contents".into(), 0x7100_0000)], vers, subs);
        let stale = RangeSet::default();
        let words = |sub: Option<u32>, at: u64| -> Result<Vec<u32>, &'static str> {
            let g = Guest { arena: &blocks, stale: &stale, unrun: None, blanket: false, log: None, sub, lax: None, watch: () };
            (0..4).map(|k| g.word(at + 4 * k).map_err(|w| w.verdict)).collect()
        };
        // The numbering: the command's own (queue, submission) gives its place among the START records; none for a submission the trace has not.
        assert_eq!(blocks.mem(crate::gpu::GFX, 1).sub, Some(0));
        assert_eq!(blocks.mem(crate::gpu::GFX, 2).sub, Some(1));
        assert_eq!(blocks.mem(crate::gpu::GFX, 9).sub, None);
        let seen = |submit: u64| words(blocks.mem(crate::gpu::GFX, submit).sub, at).map(|w| crate::gpu::desc::Vsharp::decode(&w));
        let first = seen(1).expect("submission 0 sees version 0");
        assert_eq!((first.descriptor_type(), first.unmapped_field()), (3, Some(crate::gpu::desc::V_TYPE_NOT_BUFFER)));
        let second = seen(2).expect("submission 1 sees version 1");
        assert_eq!((second.descriptor_type(), second.unmapped_field()), (0, None), "the version the submission sees is a buffer's V#");
        assert_eq!((second.base, second.num_records), (0x1000, 64));
        // Submission 2 (page version list ends at submission 1) and an unnumbered one: the page names a hole and no version covers them.
        assert_eq!(seen(3).err(), Some(refusal::DESC_NOT_PROVEN));
        assert_eq!(seen(9).err(), Some(refusal::DESC_NOT_PROVEN));
        // Another page: no hole, so the word is read from memory (not mapped here); a hole of another kind is no version (the scan reads memory).
        assert_eq!(words(Some(0), page + 0x2000).err(), Some(crate::gpu::native_frame::issue::seam::hole::ARENA_GAP));
        assert_eq!(blocks.save_hole(GuestRange { base: 0x7100_0000, len: 4 }), None);
        assert_eq!(blocks.save_hole(GuestRange { base: at, len: 4 }), Some("cpu_rewrote_between_reads"));
    }
}

#[cfg(test)]
#[path = "census_pa_counts.rs"]
mod pa_counts;
