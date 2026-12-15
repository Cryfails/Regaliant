//! The command record (part of N4, docs/NATIVE-DESIGN.md): the SGPR data a
//! native module reads, written for one command from its user data and
//! guest memory by its program's plan. The layout is the translated one
//! (`rdna::translate`: user data, resolved scalar loads, resource info
//! blocks, the program's address, image tables' LOD words, the address
//! block) followed by the native handles (`rdna::translate::native::Layout`).
//!
//! What the writer asks of its executor: guest memory to read ([`Memory`])
//! and a registry ([`Registry`]) that names the native objects behind
//! descriptors: a heap index for a T#'s view and an S#'s sampler, a device
//! address for a guest buffer range. How the registry knows them (the
//! engine's resources by identity, memoized) is the executor's; the writer
//! only follows the plan.

use rdna::analysis::{Plan, Prov, Ptr, ResKind};

/// Exact write-backs (the runtime's alone mode sets it): the guest address of the written-bit
/// map's window (`rdna::kernels::MARK_SPAN_BYTES` long), 0 while no module marks its stores. Buffers
/// are then bound at 128-byte alignment and an address entry's fourth dword is its binding's first
/// map word (the translator's `Spec::write_marks` sets bit `d % 32` of word `first + d / 32` for
/// the binding's dword `d`), `u32::MAX` outside the window.
pub static MARKS_BASE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A binding's alignment mask and its first map word (`MARKS_BASE`).
fn mark_align() -> u64 {
    if MARKS_BASE.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        127
    } else {
        3
    }
}

fn mark_word(base: u64, range: u64) -> u32 {
    let m = MARKS_BASE.load(std::sync::atomic::Ordering::Relaxed);
    if m != 0 && base >= m && base % 128 == 0 && base.saturating_add(range.max(4)) <= m + rdna::kernels::MARK_SPAN_BYTES {
        ((base - m) / 128) as u32
    } else {
        u32::MAX
    }
}
use rdna::translate::native::{HandleKind, Layout};
use rdna::translate::{self as tl, ImageDim, NumClass, Spec};

/// Guest memory as the writer reads it.
pub trait Memory {
    /// Reads `out.len()` dwords at the 4-aligned `addr`; false when any is
    /// not readable (nothing read then).
    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool;

    /// `read` from the writer's site `site` (1 a chain's pointer, 2 a descriptor's dword, 3 a
    /// descriptor's block, 4 a member's load, 5 a record's load, 6 an image table's entry), for
    /// the censuses of what reads where (`DS_NATIVE_CLEAR_READS`).
    fn read_site(&mut self, addr: u64, out: &mut [u32], site: u8) -> bool {
        let _ = site;
        self.read(addr, out)
    }
}

/// The view of an image a handle needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct View {
    pub dim: ImageDim,
    pub class: NumClass,
    pub depth: bool,
    pub storage: bool,
    /// `MIP_VIEWS` consecutive views, one per level from the T#'s base level.
    pub mips: bool,
}

/// The native objects behind descriptors.
pub trait Registry {
    /// The heap index of the view of the image `t` describes.
    fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String>;
    /// The heap index of the sampler `s` describes (with depth comparison
    /// when `compare`).
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String>;
    /// The heap index of the sampler `s` describes as the title made it, without the upscalers'
    /// texture bias: for the samplers of a program's explicit-level samples (`Handle::unbiased`).
    /// The heap index a handle of `view` that names no image reads (a guarded image, a descriptor
    /// not found, an empty table entry): a view of zeros of that kind where the registry gives one,
    /// else 0. One index for every kind held one view: a 3D or array read of it met a 2D view,
    /// which Vulkan does not allow (GPU-assisted validation, 2026-12-15).
    fn none(&mut self, _view: View) -> u32 {
        0
    }
    fn sampler_unbiased(&mut self, s: &[u32; 4]) -> Result<u32, String> {
        self.sampler(s, false)
    }
    /// The device address of guest address `addr` and the bytes the GPU's
    /// view of guest memory holds from there (`size` are wanted), if it holds
    /// `addr`. The record's range is clamped to them: the module's accesses
    /// past it read the zero page and write nothing.
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)>;
    /// Where out-of-range reads go (a zeroed page).
    fn zero_page(&self) -> u64;
}

/// The end of the engine's allocation holding a global pointer's base, from the engine's own
/// records (the runtime's `engine::record_extent`, set where it has them): None outside them.
pub static GLOBAL_EXTENT: std::sync::OnceLock<fn(u64) -> Option<u64>> = std::sync::OnceLock::new();

/// The bytes a global pointer without an extent the translator found covers (its record's range,
/// the walk's take and the executor's claim): to the end of the engine's allocation holding its
/// base where `GLOBAL_EXTENT` knows it, at most the default 256 MiB. A written one claimed its
/// whole 256 MiB of the mirror, ~840 MiB of a walk's ~2,280 bound first by such claims (runs of
/// 2026-12-07).
fn global_size(base: u64) -> u64 {
    const DEFAULT: u64 = 256 << 20;
    GLOBAL_EXTENT.get().and_then(|f| f(base)).map_or(DEFAULT, |end| end.saturating_sub(base).clamp(4, DEFAULT))
}

/// A T#'s identity: its words without the texture streaming's feedback
/// fields, which the title rewrites every frame for the textures it measures
/// (word 5 bit 25 LOD_HDW_CNT_EN, word 6 bits 0-7 the counter bank: the
/// game's 1,113 T#s a frame gave ~110 new raw keys a flip, all of them in
/// those bits; NATIVE-FINDINGS.md 2026-11-26 ~22:30). A registry keys an
/// image's views by this, and takes the feedback from the raw words.
pub fn image_identity(t: &[u32; 8]) -> [u32; 8] {
    let mut k = *t;
    k[5] &= !(1 << 25);
    k[6] &= !0xFF;
    k
}

/// What writing one record met.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Dwords read from guest memory.
    pub read: u32,
    /// Scalar loads or descriptors whose memory was not readable (zeros
    /// written).
    pub unread: u32,
    /// Descriptors or loads with a provenance the record cannot resolve.
    pub unresolved: u32,
    /// Buffers outside the GPU's view of guest memory (the zero page bound).
    pub unplaced: u32,
    /// The most T#s an image table of the record holds past the
    /// [`TABLE_LEN`] its module indexes (its V#'s size over 32 bytes; 0 when
    /// every table fits): the module reads entry `TABLE_LEN - 1` for those.
    pub table_long: u32,
    /// That table's base (guest memory).
    pub table_long_base: u64,
    /// Image tables' entries read whose words are no image's T# (their type below 8: other data),
    /// left null.
    pub not_images: u32,
    /// Images left out (null) because the flag their program reads them under is off
    /// (`Writer::guard_images`).
    pub guarded: u32,
}

/// A command's buffer ranges, load sources and image sources (`Writer::sources`), as
/// `buffer_ranges`, `load_sources` and `image_sources` give them.
#[derive(Clone, Default)]
pub struct Sources {
    pub ranges: Vec<(usize, u64, u64)>,
    pub loads: Vec<(u32, u64, u32)>,
    pub images: Vec<(u32, u64, u8)>,
    /// The loads the program reads on the GPU (`Spec::gpu_loads`): guest address and dwords. Not in
    /// the record: their pages are the walk's to take into the mirror before the command.
    pub gpu: Vec<(u64, u32)>,
    /// The typed buffers' V# word 3 (format and DST_SEL) by resource, for those the program reads
    /// or writes formatted (`Resource::formatted`): the executor's pipelines take them as the
    /// translation's formats instead of decoding them in the shader (`FORMAT_RT`).
    pub formats: Vec<(u32, u32)>,
    /// The textures the record binds whose T# enables the LOD statistics' counting
    /// (`Writer::lod_counted`), counted as the record was written; None where not counted.
    pub lod_counted: Option<u64>,
}

/// The words of a run's member record that are its own (`Writer::member`), as record dword ranges:
/// its user words, the loads and the resources it reads apart from its run's first (a read-only
/// buffer's or global base's information and address entries); those resources, and the loads it
/// reads apart (its CPU loads' record offset, address and dwords; those it reads on the GPU).
#[derive(Clone, Debug, Default)]
pub struct MemberParts {
    pub words: Vec<(u32, u32)>,
    pub res: Vec<u32>,
    pub loads: Vec<(u32, u64, u32)>,
    pub gpu: Vec<(u64, u32)>,
    /// Its record its run's first's but for its user words: its own words beyond them the first's
    /// and its own resources resolved on the GPU (`Writer::gpu_resolved`), so that the executor
    /// may write it from the first's record as placed (the runtime's item batches).
    pub pure: bool,
}

/// Why `Writer::member` made no record (the whole writer writes it then).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotMember {
    /// Its user words' count, or the first's chains, unlike its own.
    Shape = 0,
    /// A pointer, descriptor or load it reads apart did not read.
    Read = 1,
    /// A written resource's descriptor differs.
    Written = 2,
    /// An image's, sampler's or table's descriptor differs.
    Image = 3,
    /// A typed buffer's format differs (another pipeline).
    Format = 4,
    /// A buffer outside the GPU's view.
    Unplaced = 5,
}

/// A chain's value where a record's writing read none (`Writer::write_tpl`).
pub const TPL_UNKNOWN: u64 = u64::MAX;

/// One record's working state: the command's words, memory, the pointer
/// chains read so far, and the counts.
struct Ctx<'m> {
    user: &'m [u32],
    code_base: u64,
    mem: &'m mut dyn Memory,
    o: Outcome,
    /// The chains read so far (`Writer::chain`, by their number in `Writer::links`): bit `i` of
    /// `known` for chain `i` below 64, its pointer in `vals[i]` (`none`'s bit: it did not
    /// resolve), the later ones in `more`. Keyed by the plan's chain objects, equal chains under
    /// different descriptors were read again and looked up in a list that went to the heap past
    /// 16 (`Writer::ptr` 13.9% of the records' pre-walk at the level load, run -232114).
    known: u64,
    none: u64,
    vals: [u64; 64],
    more: Vec<(u32, Option<u64>)>,
}

impl<'m> Ctx<'m> {
    fn new(user: &'m [u32], code_base: u64, mem: &'m mut dyn Memory) -> Ctx<'m> {
        Ctx { user, code_base, mem, o: Outcome::default(), known: 0, none: 0, vals: [0; 64], more: Vec::new() }
    }

    fn known(&self, id: u32) -> Option<Option<u64>> {
        if id < 64 {
            let b = 1u64 << id;
            (self.known & b != 0).then(|| (self.none & b == 0).then_some(self.vals[id as usize]))
        } else {
            self.more.iter().find(|e| e.0 == id).map(|e| e.1)
        }
    }

    fn note(&mut self, id: u32, v: Option<u64>) {
        if id < 64 {
            let b = 1u64 << id;
            self.known |= b;
            match v {
                Some(x) => self.vals[id as usize] = x,
                None => self.none |= b,
            }
        } else {
            self.more.push((id, v));
        }
    }
}

/// A pointer chain's last link (`Writer::links`): user data, the program's address, or a pointer
/// read at an offset from another chain (its number, always below this one's).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Link {
    User(u16),
    Pc(u64),
    Mem(u32, u32),
}

/// A descriptor dword's provenance (`Prov`) with its chain numbered (`Writer::links`); a table
/// entry's is unknown here, as the record reads it.
#[derive(Clone, Copy, Debug)]
enum Dw {
    Unknown,
    User(u16),
    Const(u32),
    Mem(u32, u32),
    PtrLo(u32, u32),
    PtrHi(u32, u32),
}

/// A resource's descriptor as the record reads it: its dwords, and the run of them from the first
/// that are consecutive words behind one chain (chain, first offset, dwords), read as one block.
struct Desc {
    block: Option<(u32, u32, u32)>,
    dws: Vec<Dw>,
}

/// Chain `p`'s number among `links`, the chains it is read from numbered first.
fn intern(links: &mut Vec<Link>, ids: &mut std::collections::HashMap<Link, u32>, p: &Ptr) -> u32 {
    let l = match p {
        Ptr::User(i) => Link::User(*i),
        Ptr::Pc(o) => Link::Pc(*o),
        Ptr::Mem(inner, off) => Link::Mem(intern(links, ids, inner), *off),
    };
    *ids.entry(l).or_insert_with(|| {
        links.push(l);
        links.len() as u32 - 1
    })
}

/// A resource's descriptor dwords with their chains numbered (`Desc`).
fn desc_of(links: &mut Vec<Link>, ids: &mut std::collections::HashMap<Link, u32>, dwords: &[Prov]) -> Desc {
    let dws: Vec<Dw> = dwords
        .iter()
        .map(|d| match d {
            Prov::Unknown | Prov::Table(..) => Dw::Unknown,
            Prov::User(i) => Dw::User(*i),
            Prov::Const(k) => Dw::Const(*k),
            Prov::Mem(p, o) => Dw::Mem(intern(links, ids, p), *o),
            Prov::PtrLo(p, b) => Dw::PtrLo(intern(links, ids, p), *b),
            Prov::PtrHi(p, b) => Dw::PtrHi(intern(links, ids, p), *b),
        })
        .collect();
    let block = match dws.first() {
        Some(&Dw::Mem(ch, o0)) => {
            let len = dws.iter().enumerate().take_while(|&(k, d)| matches!(*d, Dw::Mem(c, o) if c == ch && o == o0.wrapping_add(4 * k as u32))).count();
            Some((ch, o0, len as u32))
        }
        _ => None,
    };
    Desc { block, dws }
}

/// A program's record writer: its offsets, made once.
pub struct Writer<'a> {
    plan: &'a Plan,
    spec: &'a Spec,
    layout: &'a Layout,
    /// Data-only scalar loads (`Plan::load_data`) left to the program's own
    /// loads on the GPU (the translator's `Spec::gpu_loads`): not read here.
    pub gpu_data: bool,
    load_offsets: Vec<u32>,
    res_info: u32,
    code_base_at: u32,
    addr_at: u32,
    /// The plan's pointer chains, each structurally distinct one once (`intern`), the loads'
    /// chains by load and the resources' descriptors by resource (`Desc`).
    links: Vec<Link>,
    load_link: Vec<u32>,
    descs: Vec<Desc>,
    /// The typed buffers whose formats the record's sources list (`Sources::formats`).
    n_formats: usize,
    /// Per resource, the guards of its image (`guard_images`): empty for most.
    guards: Vec<Vec<crate::guards::Guard>>,
}

/// The guest address bits a pointer or descriptor base carries.
const ADDR_MASK: u64 = (1 << 48) - 1;

/// Records written for programs that measure the LOD statistics, those of them binding a texture
/// whose T# enables counting, and such textures bound (diagnosis: the GetLodStats log line).
pub static LOD_RECORDS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// A T#'s LOD-statistics information for the translated sampling instructions
/// (`rdna::translate::LOD_INFO_ENABLED`): its counter bank (word 6 bits 0..7) and base level
/// (word 3 bits 12..15) when it enables counting (word 5 bit 25, LOD_HDW_CNT_EN), else 0.
pub fn lod_info(t: &[u32; 8]) -> u32 {
    if (t[5] >> 25) & 1 == 0 {
        return 0;
    }
    tl::LOD_INFO_ENABLED | (((t[3] >> 12) & 0xF) << 8) | (t[6] & 0xFF)
}

/// V# fields.
fn vsharp(w: &[u32; 4]) -> (u64, u32, u32, u8) {
    let base = w[0] as u64 | (((w[1] & 0xFFFF) as u64) << 32);
    let stride = (w[1] >> 16) & 0x3FFF;
    let oob = ((w[3] >> 28) & 3) as u8;
    (base, stride, w[2], oob)
}

/// The T# table entries an image table resource binds (the native layout's).
pub const TABLE_LEN: u32 = tl::native::NATIVE_TABLE_LEN;

/// The entries main's binding takes (`rdna::translate::IMAGE_TABLE_LEN`):
/// by default a table's later slots repeat entry `MAIN_TABLE_LEN - 1`, as
/// main's clamp reads them.
pub const MAIN_TABLE_LEN: u32 = tl::IMAGE_TABLE_LEN;

/// `DS_NATIVE_IMAGE_GUARDS=0`: no image left out by its guard (`Writer::guard_images`), for
/// comparisons.
pub fn image_guards_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_IMAGE_GUARDS").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_TABLE_LONG=1`: a table's entries past main's 64 as its V# (or
/// known extent) holds them, up to [`TABLE_LEN`].
pub fn long_tables() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TABLE_LONG").ok().as_deref() == Some("1"))
}

impl<'a> Writer<'a> {
    pub fn new(plan: &'a Plan, spec: &'a Spec, layout: &'a Layout) -> Writer<'a> {
        let mut links = Vec::new();
        let mut ids = std::collections::HashMap::new();
        let load_link = plan.loads.iter().map(|l| intern(&mut links, &mut ids, &l.ptr)).collect();
        let descs = plan.resources.iter().map(|r| desc_of(&mut links, &mut ids, &r.dwords)).collect();
        let n_formats = plan.resources.iter().filter(|r| r.kind == ResKind::Buffer && r.formatted).count();
        Writer {
            plan,
            spec,
            layout,
            gpu_data: false,
            load_offsets: tl::load_offsets(plan),
            res_info: tl::res_info_offset(plan),
            code_base_at: tl::code_base_offset(plan),
            addr_at: tl::addr_info_offset(plan),
            links,
            load_link,
            descs,
            n_formats,
            guards: Vec::new(),
        }
    }

    /// Its images' guards from the program's code (`guards::image_guards`): an image whose guard
    /// fails on its word as the record reads it is left out (index 0, the null view), as the
    /// program's branch skips its instructions. Kept only for a word behind the T#'s own chain: a
    /// run's member copies the first's handles where that chain is the same, so the same word.
    pub fn guard_images(&mut self, insts: &[rdna::Inst]) {
        if !image_guards_on() {
            return;
        }
        let gs = crate::guards::image_guards(insts, self.plan);
        if gs.iter().all(|g| g.is_empty()) {
            return;
        }
        self.guards = gs
            .into_iter()
            .enumerate()
            .map(|(r, v)| {
                let ch = self.descs.get(r).and_then(|d| d.block).filter(|b| b.2 >= 8).map(|b| b.0);
                v.into_iter().filter(|g| self.load_link.get(g.load as usize).copied() == ch && ch.is_some()).collect()
            })
            .collect();
    }

    /// Per resource, the guards of its image (`guard_images`; empty when it has none).
    pub fn guards(&self) -> &[Vec<crate::guards::Guard>] {
        &self.guards
    }

    /// Whether resource `r`'s image is left out: one of its guards fails on its word as memory
    /// holds it (read in the same pass as the record's copy of that load, which the module tests).
    /// A load the program reads on the GPU (`gpu_load`, a data-only word as the particle program's
    /// flag) is read here too: the T# beside it in the same table is read from guest memory as
    /// well, and the T#s read again at execution are the walk's (all but 33 of 7.2 million, run
    /// -163444). Skipped, the particle program's guard never ran in play (that run).
    fn guarded_out(&self, r: usize, c: &mut Ctx) -> bool {
        let Some(gs) = self.guards.get(r) else { return false };
        for g in gs {
            let k = g.load as usize;
            let l = &self.plan.loads[k];
            let Some(a) = self.chain(self.load_link[k], c).and_then(|b| b.checked_add(l.offset as u64 + 4 * g.dword as u64)) else { continue };
            let mut w = [0u32];
            if c.mem.read_site(a, &mut w, 5) && !g.holds(w[0]) {
                return true;
            }
        }
        false
    }

    /// The record's size in dwords.
    pub fn dwords(&self) -> usize {
        self.layout.dwords as usize
    }

    /// Chain `id`'s pointer (`links`): each read once a record.
    fn chain(&self, id: u32, c: &mut Ctx) -> Option<u64> {
        match self.links[id as usize] {
            Link::User(i) => Some((*c.user.get(i as usize)? as u64 | ((*c.user.get(i as usize + 1)? as u64) << 32)) & ADDR_MASK),
            Link::Pc(off) => Some(c.code_base + off),
            Link::Mem(inner, off) => {
                if let Some(v) = c.known(id) {
                    return v;
                }
                let v = (|| {
                    let base = self.chain(inner, c)?.checked_add(off as u64)?;
                    let mut w = [0u32; 2];
                    if !c.mem.read_site(base, &mut w, 1) {
                        c.o.unread += 1;
                        return None;
                    }
                    c.o.read += 2;
                    Some((w[0] as u64 | ((w[1] as u64) << 32)) & ADDR_MASK)
                })();
                c.note(id, v);
                v
            }
        }
    }

    fn dw(&self, d: Dw, c: &mut Ctx) -> Option<u32> {
        match d {
            Dw::User(i) => c.user.get(i as usize).copied(),
            Dw::Const(k) => Some(k),
            Dw::Mem(ch, off) => {
                let a = self.chain(ch, c)?.checked_add(off as u64)?;
                let mut w = [0u32];
                if !c.mem.read_site(a, &mut w, 2) {
                    c.o.unread += 1;
                    return None;
                }
                c.o.read += 1;
                Some(w[0])
            }
            Dw::PtrLo(ch, b) => Some((self.chain(ch, c)? + b as u64) as u32),
            Dw::PtrHi(ch, b) => Some(((self.chain(ch, c)? + b as u64) >> 32) as u32),
            Dw::Unknown => None,
        }
    }

    /// Resource `r`'s descriptor dwords, or None (counted) when one does not resolve.
    /// Consecutive dwords behind one chain are read as one block.
    fn desc<const N: usize>(&self, r: usize, c: &mut Ctx) -> Option<[u32; N]> {
        let d = &self.descs[r];
        let mut w = [0u32; N];
        if d.dws.len() < N {
            c.o.unresolved += 1;
            return None;
        }
        if let Some((ch, o0, len)) = d.block {
            if len as usize >= N {
                let Some(base) = self.chain(ch, c) else {
                    c.o.unresolved += 1;
                    return None;
                };
                if !c.mem.read_site(base + o0 as u64, &mut w, 3) {
                    c.o.unread += 1;
                    c.o.unresolved += 1;
                    return None;
                }
                c.o.read += N as u32;
                return Some(w);
            }
        }
        for (k, &p) in d.dws[..N].iter().enumerate() {
            match self.dw(p, c) {
                Some(v) => w[k] = v,
                None => {
                    c.o.unresolved += 1;
                    return None;
                }
            }
        }
        Some(w)
    }

    /// Whether resource `r` is a buffer the program resolves on the GPU (`Spec::gpu_res`): its V#
    /// read by the shader from the mirror, its information and address entries unused but for the
    /// mirror's address the executor places there (`Exec::place`).
    pub fn gpu_resolved(&self, r: usize) -> bool {
        r < 64 && (self.spec.gpu_res >> r) & 1 != 0
    }

    /// The loads the program reads on the GPU (`gpu_load`).
    fn n_gpu(&self) -> usize {
        if self.spec.gpu_loads == 0 && !self.gpu_data {
            return 0;
        }
        (0..self.plan.loads.len()).filter(|&i| self.gpu_load(i)).count()
    }

    /// The guest ranges the command's buffers and global bases name:
    /// (resource, 4-aligned base, bytes), as the record binds them (checks
    /// copy these to run the command on copies of its inputs).
    pub fn buffer_ranges(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory) -> Vec<(usize, u64, u64)> {
        let mut c = Ctx::new(user, code_base, mem);
        self.buffer_ranges_in(&mut c)
    }

    /// `buffer_ranges`, `load_sources` and `image_sources` in one pass over one chain memo: the
    /// walk asked for each up to four times a command, its pointer chains read again each time
    /// (~15% of the walk with the pointer chase, run -005705).
    pub fn sources(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory) -> Sources {
        let mut c = Ctx::new(user, code_base, mem);
        Sources { ranges: self.buffer_ranges_in(&mut c), loads: self.load_sources_in(&mut c), images: self.image_sources_in(&mut c), gpu: self.gpu_sources_in(&mut c), formats: Vec::new(), lod_counted: None }
    }

    /// Whether the program reads load `i` on the GPU (`Spec::gpu_loads`), or the walk's data-only
    /// rule leaves it there (`gpu_data`).
    fn gpu_load(&self, i: usize) -> bool {
        (i < 64 && (self.spec.gpu_loads >> i) & 1 != 0) || (self.gpu_data && self.plan.load_data.get(i).copied().unwrap_or(false))
    }

    /// The loads the program reads on the GPU: guest address and dwords (`Sources::gpu`).
    fn gpu_sources_in(&self, c: &mut Ctx) -> Vec<(u64, u32)> {
        let mut v = Vec::new();
        if self.spec.gpu_loads == 0 && !self.gpu_data {
            return v;
        }
        for (i, l) in self.plan.loads.iter().enumerate() {
            if !self.gpu_load(i) {
                continue;
            }
            let Some(base) = self.chain(self.load_link[i], c) else { continue };
            if let Some(a) = base.checked_add(l.offset as u64) {
                v.push((a, l.dwords));
            }
        }
        v
    }

    fn buffer_ranges_in(&self, c: &mut Ctx) -> Vec<(usize, u64, u64)> {
        let mut c = c;
        let mut v = Vec::with_capacity(self.plan.resources.len());
        for (i, r) in self.plan.resources.iter().enumerate() {
            match r.kind {
                ResKind::Buffer => {
                    if let Some(w) = self.desc::<4>(i, &mut c) {
                        let (base, stride, records, _) = vsharp(&w);
                        let extent = if stride == 0 { records as u64 } else { records as u64 * stride as u64 };
                        let bias = base & 3;
                        v.push((i, base - bias, (bias + extent).next_multiple_of(4)));
                    }
                }
                ResKind::Global => {
                    if let Some(w) = self.desc::<2>(i, &mut c) {
                        let base = (w[0] as u64 | ((w[1] as u64) << 32)) & ADDR_MASK;
                        let size = r.extent.map_or_else(|| global_size(base), |e| e as u64);
                        let bias = base & 3;
                        v.push((i, base - bias, (bias + size).next_multiple_of(4)));
                    }
                }
                _ => {}
            }
        }
        v
    }

    /// Where the record's scalar-load words come from: (the record's dword
    /// offset, guest address, dwords) for each load whose pointer resolves,
    /// as `write` reads them.
    pub fn load_sources(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory) -> Vec<(u32, u64, u32)> {
        let mut c = Ctx::new(user, code_base, mem);
        self.load_sources_in(&mut c)
    }

    fn load_sources_in(&self, c: &mut Ctx) -> Vec<(u32, u64, u32)> {
        let mut v = Vec::with_capacity(self.plan.loads.len());
        for (i, l) in self.plan.loads.iter().enumerate() {
            if self.gpu_load(i) {
                continue;
            }
            let Some(base) = self.chain(self.load_link[i], c) else { continue };
            if let Some(a) = base.checked_add(l.offset as u64) {
                v.push((self.load_offsets[i], a, l.dwords));
            }
        }
        v
    }

    /// The guest address each image handle's T# is read from (eight dwords in a row of one
    /// pointer's memory), with the handle's first dword in the record and its kind (0 sampled,
    /// 1 storage, 2 storage mips, 3 sampled 3D-or-2D: two indices). Tables and T#s from user data
    /// are left out. The every-frame executor reads them again when the work runs: the title
    /// writes some after submitting it.
    pub fn image_sources(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory) -> Vec<(u32, u64, u8)> {
        let mut c = Ctx::new(user, code_base, mem);
        self.image_sources_in(&mut c)
    }

    fn image_sources_in(&self, c: &mut Ctx) -> Vec<(u32, u64, u8)> {
        let mut v = Vec::with_capacity(self.layout.handles.len());
        for h in &self.layout.handles {
            let kind = match h.kind {
                HandleKind::Sampled { .. } => 0u8,
                HandleKind::Storage { .. } => 1,
                HandleKind::StorageMips { .. } => 2,
                HandleKind::Sampled3dOr2d { .. } => 3,
                _ => continue,
            };
            let Some(d) = self.descs.get(h.resource) else { continue };
            if !self.guards.is_empty() && self.guarded_out(h.resource, c) {
                continue;
            }
            if let Some((ch, o0, len)) = d.block {
                if len >= 8 {
                    if let Some(a) = self.chain(ch, c).and_then(|b| b.checked_add(o0 as u64)) {
                        v.push((h.at, a, kind));
                    }
                }
            }
        }
        v
    }

    /// The dword offset of resource `r`'s address entry in the record
    /// (device address lo, hi, range, mark word).
    pub fn address_entry(&self, r: usize) -> usize {
        (self.addr_at + tl::ADDR_HEADER_DWORDS + tl::ADDR_INFO_DWORDS * r as u32) as usize
    }

    /// Resource `i`'s (a buffer's) information and address entries from its V# (`write_inner`,
    /// `member`): its range in guest memory as the sources list it (4-aligned base, bytes).
    fn buffer_entry(&self, i: usize, v: &[u32; 4], zp: u64, reg: &mut dyn Registry, out: &mut [u32], o: &mut Outcome) -> (u64, u64) {
        let ri = (self.res_info + tl::RES_INFO_DWORDS * i as u32) as usize;
        let ai = self.address_entry(i);
        let (base, stride, records, oob) = vsharp(v);
        let extent = if stride == 0 { records as u64 } else { records as u64 * stride as u64 };
        let b3 = base & 3;
        // (Resolved on the GPU: its entries left as the zeroed record has them, so that records
        // differing only in such buffers are alike but for their user words; the shader checks the
        // span itself. Its range for the takes as any buffer's.)
        if self.gpu_resolved(i) {
            out[ai + 3] = u32::MAX;
            return (base - b3, (b3 + extent).next_multiple_of(4));
        }
        let limit = if oob <= 1 && stride != 0 { records } else { u32::MAX };
        let bias = base & mark_align();
        let range = (bias + extent).next_multiple_of(4);
        out[ri] = bias as u32;
        out[ri + 1] = stride;
        out[ri + 2] = extent.min(u32::MAX as u64) as u32;
        out[ri + 3] = limit;
        match reg.address(base - bias, range.max(4)) {
            Some((va, avail)) => {
                out[ai] = va as u32;
                out[ai + 1] = (va >> 32) as u32;
                out[ai + 2] = range.min(avail).min(u32::MAX as u64) as u32;
                out[ai + 3] = mark_word(base - bias, range.min(avail));
            }
            None => {
                o.unplaced += 1;
                out[ai] = zp as u32;
                out[ai + 1] = (zp >> 32) as u32;
                out[ai + 2] = 0;
                out[ai + 3] = u32::MAX;
            }
        }
        (base - b3, (b3 + extent).next_multiple_of(4))
    }

    /// Resource `i`'s (a global base's) information and address entries from its pointer
    /// (`buffer_entry`'s).
    fn global_entry(&self, i: usize, w: &[u32; 2], zp: u64, reg: &mut dyn Registry, out: &mut [u32], o: &mut Outcome) -> (u64, u64) {
        let ri = (self.res_info + tl::RES_INFO_DWORDS * i as u32) as usize;
        let ai = self.address_entry(i);
        let base = (w[0] as u64 | ((w[1] as u64) << 32)) & ADDR_MASK;
        let size = self.plan.resources[i].extent.map_or_else(|| global_size(base), |e| e as u64);
        let b3 = base & 3;
        let bias = base & mark_align();
        out[ri] = bias as u32;
        out[ri + 2] = size.min(u32::MAX as u64) as u32;
        out[ri + 3] = u32::MAX;
        match reg.address(base - bias, (bias + size).next_multiple_of(4)) {
            Some((va, avail)) => {
                out[ai] = va as u32;
                out[ai + 1] = (va >> 32) as u32;
                out[ai + 2] = (bias + size).min(avail).min(u32::MAX as u64) as u32;
                out[ai + 3] = mark_word(base - bias, (bias + size).min(avail));
            }
            None => {
                o.unplaced += 1;
                out[ai] = zp as u32;
                out[ai + 1] = (zp >> 32) as u32;
                out[ai + 2] = 0;
                out[ai + 3] = u32::MAX;
            }
        }
        (base - b3, (b3 + size).next_multiple_of(4))
    }

    /// The chains' values a record's writing read, by their number (`TPL_UNKNOWN` where it read
    /// none: `write_tpl`).
    fn link_values(&self, c: &mut Ctx, l: &mut Vec<u64>) {
        l.clear();
        for id in 0..self.links.len() as u32 {
            let v = match self.links[id as usize] {
                Link::User(_) | Link::Pc(_) => self.chain(id, c),
                Link::Mem(..) => c.known(id).flatten(),
            };
            l.push(v.unwrap_or(TPL_UNKNOWN));
        }
    }

    /// A member of a run of this program's commands (core system 3, NATIVE-DESIGN.md 8 (3)): its
    /// run's first record (`write_tpl`'s user words, chains' values, words and sources) with this
    /// command's user words, and what they reach apart from the first's read again: each chain in
    /// its order, a pointer read where the first's was being the first's (memory read moments
    /// before, as the whole writer would read it), the loads whose pointers differ, and the
    /// read-only buffers and global bases whose descriptors differ (their entries written as the
    /// whole writer writes them). Its words into `out`, its sources into `srcs`, the words,
    /// resources and loads that are its own into `parts`; `vary` a scratch list. The dwords it
    /// read, or why it is no member: an image, sampler, table or written resource whose descriptor
    /// differs (a written buffer or global base read again with `written`), a typed buffer of
    /// another format, a read that failed.
    #[allow(clippy::too_many_arguments)]
    pub fn member(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, first: (&[u32], &[u64], &[u32], &Sources), out: &mut [u32], srcs: &mut Sources, parts: &mut MemberParts, vary: &mut Vec<bool>, written: bool) -> Result<u32, NotMember> {
        let (f_user, f_links, f_rec, f_srcs) = first;
        let n = self.dwords();
        if user.len() != f_user.len() || f_links.len() != self.links.len() || out.len() < n || f_rec.len() < n {
            return Err(NotMember::Shape);
        }
        let mut c = Ctx::new(user, code_base, mem);
        let c = &mut c;
        // The chains, each after those it is read from.
        vary.clear();
        for (id, &f) in f_links.iter().enumerate() {
            let v = match self.links[id] {
                Link::User(_) | Link::Pc(_) => self.chain(id as u32, c).unwrap_or(TPL_UNKNOWN),
                // (One the first's writing did not read: nor does this one's.)
                Link::Mem(..) if f == TPL_UNKNOWN => TPL_UNKNOWN,
                Link::Mem(inner, _) if !vary[inner as usize] => {
                    c.note(id as u32, Some(f));
                    f
                }
                Link::Mem(..) => self.chain(id as u32, c).ok_or(NotMember::Read)?,
            };
            vary.push(v != f);
        }
        out[..n].copy_from_slice(&f_rec[..n]);
        let k = user.len().min(tl::SGPR_DATA_USER as usize);
        out[..k].copy_from_slice(&user[..k]);
        parts.words.clear();
        parts.res.clear();
        parts.loads.clear();
        parts.gpu.clear();
        parts.pure = false;
        // (The lists every member fills made once at their length, the first's: grown push by push
        // they were over half of a member's time on the records' thread, mimalloc's growths and
        // their copies, run -120051.)
        parts.words.reserve(1 + 2 * f_srcs.ranges.len() + f_srcs.loads.len());
        if k > 0 {
            parts.words.push((0, k as u32));
        }
        srcs.ranges.clear();
        srcs.ranges.extend_from_slice(&f_srcs.ranges);
        srcs.images.clear();
        srcs.images.extend_from_slice(&f_srcs.images);
        srcs.formats.clear();
        srcs.formats.extend_from_slice(&f_srcs.formats);
        srcs.lod_counted = f_srcs.lod_counted;
        srcs.loads.clear();
        srcs.loads.reserve(f_srcs.loads.len());
        srcs.gpu.clear();
        srcs.gpu.reserve(f_srcs.gpu.len());
        // The resources whose descriptors come through a chain that differs, or from user words that
        // differ: read again where they are read-only buffers or global bases.
        let zp = reg.zero_page();
        for (i, r) in self.plan.resources.iter().enumerate() {
            let differs = self.descs[i].dws.iter().any(|&d| match d {
                Dw::Mem(ch, _) | Dw::PtrLo(ch, _) | Dw::PtrHi(ch, _) => vary[ch as usize],
                Dw::User(u) => user.get(u as usize) != f_user.get(u as usize),
                Dw::Unknown | Dw::Const(_) => false,
            });
            if !differs {
                continue;
            }
            // (A written buffer's or global base's read again as a read-only one's with `written`:
            // the walk and the executor take its ranges as the member's own.)
            if r.written && !(written && matches!(r.kind, ResKind::Buffer | ResKind::Global)) {
                return Err(NotMember::Written);
            }
            let range = match r.kind {
                ResKind::Buffer => {
                    let v = self.desc::<4>(i, c).ok_or(NotMember::Read)?;
                    if r.formatted && f_srcs.formats.iter().find(|e| e.0 == i as u32).map(|e| e.1) != Some(v[3]) {
                        return Err(NotMember::Format);
                    }
                    self.buffer_entry(i, &v, zp, reg, out, &mut c.o)
                }
                ResKind::Global => {
                    let w = self.desc::<2>(i, c).ok_or(NotMember::Read)?;
                    self.global_entry(i, &w, zp, reg, out, &mut c.o)
                }
                ResKind::Image | ResKind::Sampler | ResKind::ImageTable => return Err(NotMember::Image),
            };
            if c.o.unplaced > 0 {
                return Err(NotMember::Unplaced);
            }
            let e = srcs.ranges.iter_mut().find(|e| e.0 == i).ok_or(NotMember::Read)?;
            (e.1, e.2) = range;
            let ri = self.res_info + tl::RES_INFO_DWORDS * i as u32;
            let ai = self.address_entry(i) as u32;
            parts.words.push((ri, ri + tl::RES_INFO_DWORDS));
            parts.words.push((ai, ai + tl::ADDR_INFO_DWORDS));
            parts.res.push(i as u32);
        }
        // The loads: those whose pointers differ read again.
        for (i, l) in self.plan.loads.iter().enumerate() {
            let ch = self.load_link[i];
            let own = vary[ch as usize];
            let a = self.chain(ch, c).and_then(|b| b.checked_add(l.offset as u64));
            if self.gpu_load(i) {
                if let Some(a) = a {
                    srcs.gpu.push((a, l.dwords));
                    if own {
                        parts.gpu.push((a, l.dwords));
                    }
                }
                continue;
            }
            let at = self.load_offsets[i];
            let a = a.ok_or(NotMember::Read)?;
            srcs.loads.push((at, a, l.dwords));
            if own {
                let dst = &mut out[at as usize..(at + l.dwords) as usize];
                if !c.mem.read_site(a, dst, 4) {
                    return Err(NotMember::Read);
                }
                c.o.read += l.dwords;
                parts.words.push((at, at + l.dwords));
                parts.loads.push((at, a, l.dwords));
            }
        }
        Ok(c.o.read)
    }

    /// Writes the record of a command with these user data words into `out`
    /// (`dwords()` long). `code_base`: the program's guest address.
    pub fn write(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, out: &mut [u32]) -> Result<Outcome, String> {
        self.write_ex(user, code_base, mem, reg, out, None)
    }

    /// `write`, and with `srcs` the command's `sources` as well, from the same pass: the pointers
    /// and descriptors the record reads are those the sources name (a second pass read them all
    /// again, ~33% of the walk the record writing, run -011019).
    pub fn write_ex(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, out: &mut [u32], srcs: Option<&mut Sources>) -> Result<Outcome, String> {
        self.write_all(user, code_base, mem, reg, out, srcs, None)
    }

    /// `write_ex` with its sources, and the chains' values as it read them by their number
    /// (`TPL_UNKNOWN` where it read none) into `links`: a run's first record, whose members
    /// `member` makes from it.
    #[allow(clippy::too_many_arguments)]
    pub fn write_tpl(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, out: &mut [u32], srcs: &mut Sources, links: &mut Vec<u64>) -> Result<Outcome, String> {
        self.write_all(user, code_base, mem, reg, out, Some(srcs), Some(links))
    }

    #[allow(clippy::too_many_arguments)]
    fn write_all(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, out: &mut [u32], mut srcs: Option<&mut Sources>, links: Option<&mut Vec<u64>>) -> Result<Outcome, String> {
        if out.len() < self.dwords() {
            return Err(format!("record of {} dwords for a layout of {}", out.len(), self.dwords()));
        }
        let r = self.write_inner(user, code_base, mem, reg, out, srcs.as_deref_mut(), links);
        if self.spec.lod_stats {
            use std::sync::atomic::Ordering::Relaxed;
            let counted = self.lod_counted(out);
            if let Some(s) = srcs {
                s.lod_counted = Some(counted);
            }
            LOD_RECORDS[0].fetch_add(1, Relaxed);
            if counted > 0 {
                LOD_RECORDS[1].fetch_add(1, Relaxed);
                LOD_RECORDS[2].fetch_add(counted, Relaxed);
            }
        }
        r
    }

    /// The textures a record written by this writer binds whose T# enables the LOD statistics'
    /// counting (their info words, `lod_info`): a command binding none needs no statistics, its
    /// sampling instructions' counting never runs.
    pub fn lod_counted(&self, rec: &[u32]) -> u64 {
        let ri = self.res_info as usize;
        let mut counted = 0u64;
        for (i, res) in self.plan.resources.iter().enumerate() {
            match res.kind {
                ResKind::Image => {
                    if rec.get(ri + tl::RES_INFO_DWORDS as usize * i).is_some_and(|&w| w >= tl::LOD_INFO_ENABLED) {
                        counted += 1;
                    }
                }
                ResKind::ImageTable => {
                    let at = (tl::lod_info_offset(self.plan) + tl::IMAGE_TABLE_LEN * tl::table_slot(self.plan, i)) as usize;
                    counted += rec.get(at..at + tl::IMAGE_TABLE_LEN as usize).map_or(0, |s| s.iter().filter(|&&w| w >= tl::LOD_INFO_ENABLED).count() as u64);
                }
                _ => {}
            }
        }
        counted
    }

    #[allow(clippy::too_many_arguments)]
    fn write_inner(&self, user: &[u32], code_base: u64, mem: &mut dyn Memory, reg: &mut dyn Registry, out: &mut [u32], mut srcs: Option<&mut Sources>, links: Option<&mut Vec<u64>>) -> Result<Outcome, String> {
        if let Some(s) = srcs.as_deref_mut() {
            *s = Sources { ranges: Vec::with_capacity(self.plan.resources.len()), loads: Vec::with_capacity(self.plan.loads.len()), images: Vec::new(), gpu: Vec::with_capacity(self.n_gpu()), formats: Vec::with_capacity(self.n_formats), lod_counted: None };
        }
        let mut c = Ctx::new(user, code_base, mem);
        let c = &mut c;
        out[..self.dwords()].fill(0);
        let n = user.len().min(tl::SGPR_DATA_USER as usize);
        out[..n].copy_from_slice(&user[..n]);
        // Scalar loads (the CPU path's resolved words; those read on the GPU only listed).
        for (i, l) in self.plan.loads.iter().enumerate() {
            if self.gpu_load(i) {
                if let Some(s) = srcs.as_deref_mut() {
                    if let Some(a) = self.chain(self.load_link[i], c).and_then(|b| b.checked_add(l.offset as u64)) {
                        s.gpu.push((a, l.dwords));
                    }
                }
                continue;
            }
            let at = self.load_offsets[i] as usize;
            let Some(base) = self.chain(self.load_link[i], c) else {
                c.o.unresolved += 1;
                continue;
            };
            let dst = &mut out[at..at + l.dwords as usize];
            if let (Some(s), Some(a)) = (srcs.as_deref_mut(), base.checked_add(l.offset as u64)) {
                s.loads.push((self.load_offsets[i], a, l.dwords));
            }
            if base.checked_add(l.offset as u64).is_some_and(|a| c.mem.read_site(a, dst, 5)) {
                c.o.read += l.dwords;
            } else {
                dst.fill(0);
                c.o.unread += 1;
            }
        }
        // The address block's header: the zero page (no page table).
        let zp = reg.zero_page();
        out[self.addr_at as usize] = zp as u32;
        out[self.addr_at as usize + 1] = (zp >> 32) as u32;
        // Resources.
        for (i, r) in self.plan.resources.iter().enumerate() {
            match r.kind {
                ResKind::Buffer => {
                    let Some(v) = self.desc::<4>(i, c) else {
                        let ai = self.address_entry(i);
                        out[ai] = zp as u32;
                        out[ai + 1] = (zp >> 32) as u32;
                        continue;
                    };
                    let range = self.buffer_entry(i, &v, zp, reg, out, &mut c.o);
                    if let Some(s) = srcs.as_deref_mut() {
                        s.ranges.push((i, range.0, range.1));
                        if r.formatted {
                            s.formats.push((i as u32, v[3]));
                        }
                    }
                }
                ResKind::Global => {
                    let Some(w) = self.desc::<2>(i, c) else { continue };
                    let range = self.global_entry(i, &w, zp, reg, out, &mut c.o);
                    if let Some(s) = srcs.as_deref_mut() {
                        s.ranges.push((i, range.0, range.1));
                    }
                }
                ResKind::Image | ResKind::Sampler | ResKind::ImageTable => {}
            }
        }
        // Handles.
        for h in &self.layout.handles {
            let r = &self.plan.resources[h.resource];
            let at = h.at as usize;
            // (An image its program reads only under a flag its word leaves off: none, `guard_images`.)
            if !self.guards.is_empty() && matches!(h.kind, HandleKind::Sampled { .. } | HandleKind::Storage { .. } | HandleKind::StorageMips { .. } | HandleKind::Sampled3dOr2d { .. }) && self.guarded_out(h.resource, c) {
                out[at..at + h.dwords as usize].fill(0);
                match h.kind {
                    HandleKind::Sampled { dim, class, depth } => out[at] = reg.none(View { dim, class, depth, storage: false, mips: false }),
                    HandleKind::Storage { dim, class } => out[at] = reg.none(View { dim, class, depth: false, storage: true, mips: false }),
                    HandleKind::StorageMips { dim, class } => out[at] = reg.none(View { dim, class, depth: false, storage: true, mips: true }),
                    HandleKind::Sampled3dOr2d { class, depth, cube } => {
                        out[at] = reg.none(View { dim: if cube { ImageDim::CubeArray } else { ImageDim::D3 }, class, depth, storage: false, mips: false });
                        out[at + 1] = reg.none(View { dim: ImageDim::D2, class, depth, storage: false, mips: false });
                    }
                    _ => {}
                }
                if self.spec.lod_stats {
                    out[(self.res_info + tl::RES_INFO_DWORDS * h.resource as u32) as usize] = 0;
                }
                c.o.guarded += 1;
                continue;
            }
            match h.kind {
                HandleKind::Sampled { dim, class, .. } | HandleKind::Storage { dim, class } | HandleKind::StorageMips { dim, class } => {
                    let depth = matches!(h.kind, HandleKind::Sampled { depth: true, .. });
                    let storage = !matches!(h.kind, HandleKind::Sampled { .. });
                    let mips = matches!(h.kind, HandleKind::StorageMips { .. });
                    if let Some(t) = self.desc::<8>(h.resource, c) {
                        out[at] = reg.image(&t, View { dim, class, depth, storage, mips })?;
                        if self.spec.lod_stats && !storage {
                            out[(self.res_info + tl::RES_INFO_DWORDS * h.resource as u32) as usize] = lod_info(&t);
                        }
                    } else {
                        out[at] = reg.none(View { dim, class, depth, storage, mips });
                    }
                }
                HandleKind::Sampled3dOr2d { class, depth, cube } => {
                    if let Some(t) = self.desc::<8>(h.resource, c) {
                        out[at] = reg.image(&t, View { dim: if cube { ImageDim::CubeArray } else { ImageDim::D3 }, class, depth, storage: false, mips: false })?;
                        out[at + 1] = reg.image(&t, View { dim: ImageDim::D2, class, depth, storage: false, mips: false })?;
                        if self.spec.lod_stats {
                            out[(self.res_info + tl::RES_INFO_DWORDS * h.resource as u32) as usize] = lod_info(&t);
                        }
                    } else {
                        out[at] = reg.none(View { dim: if cube { ImageDim::CubeArray } else { ImageDim::D3 }, class, depth, storage: false, mips: false });
                        out[at + 1] = reg.none(View { dim: ImageDim::D2, class, depth, storage: false, mips: false });
                    }
                }
                HandleKind::Sampler => {
                    if let Some(s) = self.desc::<4>(h.resource, c) {
                        out[at] = if h.unbiased { reg.sampler_unbiased(&s)? } else { reg.sampler(&s, false)? };
                        out[at + 1] = reg.sampler(&s, true)?;
                        if h.dwords >= 3 {
                            out[at + 2] = reg.sampler_unbiased(&s)?;
                        }
                    }
                }
                HandleKind::Table { dim, class } => {
                    // The table's base: an s_buffer_load table's V# (the resource's dwords), or
                    // for a T#-sized s_load at a run-time offset a pointer (two dwords: the base
                    // plus the immediate offset, where the translator's index counts from;
                    // `Resource::extent` its length when the program also reads its entries at
                    // constant offsets).
                    let pointer = r.dwords.len() == 2;
                    let mut v_entries = 0u32;
                    let base = if pointer {
                        let Some(p) = self.desc::<2>(h.resource, c) else { continue };
                        (p[0] as u64 | ((p[1] as u64) << 32)) & ADDR_MASK
                    } else {
                        let Some(v) = self.desc::<4>(h.resource, c) else { continue };
                        let (b, stride, records, _) = vsharp(&v);
                        let bytes = if stride == 0 { records as u64 } else { records as u64 * stride as u64 };
                        let n = (bytes / 32).min(u32::MAX as u64) as u32;
                        v_entries = n;
                        if n > MAIN_TABLE_LEN && n > c.o.table_long {
                            c.o.table_long = n;
                            c.o.table_long_base = b;
                        }
                        b
                    };
                    // (A V#'s table as many entries as its V# holds, up to main's 64 or, with long
                    // tables, as many as the module indexes: the scalar unit reads zeros past a
                    // buffer's records, so entries past them are no images. Read as main reads
                    // them, 64 whatever the V# held, the entries past short tables were other data
                    // read as T#s, views of images up to 15411x4707 at the level load, one of them
                    // in guest memory (9836x14951, 0.56-2.6 GB) made in most boots: a 117-201 ms
                    // hitch, and the memory it held tipped the boots into pressure, run -032025,
                    // NATIVE-FINDINGS 2026-12-03. A pointer table of unknown length: main's 64,
                    // its entries of no image type null, below.)
                    let limit = if long_tables() { TABLE_LEN } else { MAIN_TABLE_LEN };
                    let entries = match (pointer, r.extent) {
                        (true, Some(e)) => (e / 32).clamp(1, limit),
                        (false, _) => v_entries.min(limit),
                        _ => MAIN_TABLE_LEN,
                    } as usize;
                    // (The entries' LOD-statistics information: main's 64 a table, the translated
                    // sampling of an entry past them counting nothing.)
                    let lod_at = (self.spec.lod_stats && self.plan.resources[h.resource].kind == ResKind::ImageTable).then(|| (tl::lod_info_offset(self.plan) + tl::IMAGE_TABLE_LEN * tl::table_slot(self.plan, h.resource)) as usize);
                    // (Every slot first the none index of the table's view: an empty entry, one of
                    // no image type, and the slots past the last entry read zeros of its kind.)
                    let none = reg.none(View { dim, class, depth: false, storage: false, mips: false });
                    if none != 0 {
                        let slots = if long_tables() { TABLE_LEN } else { MAIN_TABLE_LEN } as usize;
                        out[at..at + slots.min(h.dwords as usize)].fill(none);
                    }
                    for k in 0..entries {
                        let mut t = [0u32; 8];
                        if !c.mem.read_site(base + 32 * k as u64, &mut t, 6) {
                            c.o.unread += 1;
                            break;
                        }
                        c.o.read += 8;
                        if let Some(l) = lod_at.filter(|_| k < tl::IMAGE_TABLE_LEN as usize) {
                            out[l + k] = lod_info(&t);
                        }
                        // (An all-zero entry is no image: index 0, the heap's null view.)
                        if t.iter().any(|&w| w != 0) {
                            // (Nor one whose type is no image's (8-15): other data read as an entry,
                            // in a pointer table of unknown length what follows its last. Not cut
                            // there: a stale slot may lie before entries the program reads.)
                            if t[3] >> 28 < 8 {
                                c.o.not_images += 1;
                                continue;
                            }
                            match reg.image(&t, View { dim, class, depth: false, storage: false, mips: false }) {
                                Ok(i) => out[at + k] = i,
                                // (A pointer table of unknown length: what follows its last entry is
                                // other data.)
                                Err(_) if pointer && r.extent.is_none() && k > 0 => break,
                                Err(e) => return Err(e),
                            }
                        }
                    }
                    // (The slots past main's 64 that no entry filled: entry 63's, the one main's
                    // clamp gives an index past it.)
                    if entries <= MAIN_TABLE_LEN as usize {
                        let last = out[at + MAIN_TABLE_LEN as usize - 1];
                        for k in MAIN_TABLE_LEN as usize..TABLE_LEN as usize {
                            out[at + k] = last;
                        }
                    }
                }
            }
        }
        // The program's address (s_getpc_b64, the loop watchdog).
        out[self.code_base_at as usize] = code_base as u32;
        out[self.code_base_at as usize + 1] = (code_base >> 32) as u32;
        let _ = self.spec;
        // (The image sources from the same pointers, read once: `image_sources`.)
        if let Some(sr) = srcs {
            sr.images = self.image_sources_in(c);
        }
        if let Some(l) = links {
            self.link_values(c, l);
        }
        Ok(c.o)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::analysis::{Resource, ScalarLoad};
    use std::collections::HashMap;

    struct Mem(HashMap<u64, u32>);
    impl Memory for Mem {
        fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
            for (k, o) in out.iter_mut().enumerate() {
                match self.0.get(&(addr + 4 * k as u64)) {
                    Some(&v) => *o = v,
                    None => return false,
                }
            }
            true
        }
    }

    #[derive(Default)]
    struct Reg {
        images: Vec<([u32; 8], View)>,
        samplers: Vec<([u32; 4], bool)>,
    }
    impl Registry for Reg {
        fn image(&mut self, t: &[u32; 8], view: View) -> Result<u32, String> {
            self.images.push((*t, view));
            Ok(100 + self.images.len() as u32)
        }
        fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
            self.samplers.push((*s, compare));
            Ok(200 + self.samplers.len() as u32)
        }
        fn address(&mut self, addr: u64, _size: u64) -> Option<(u64, u64)> {
            (addr >= 0x10_0000_0000).then(|| (0xD000_0000_0000 + (addr - 0x10_0000_0000), u64::MAX))
        }
        fn zero_page(&self) -> u64 {
            0xD100_0000_0000
        }
    }

    fn spec(resources: Vec<tl::ResSpec>) -> Spec {
        let mut s = crate::compile::native_spec_plain(tl::Stage::Fragment);
        s.resources = resources;
        s
    }

    fn res(kind: ResKind, dwords: Vec<Prov>) -> Resource {
        Resource { kind, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None }
    }

    /// A pixel program's plan as the analysis gives it: a table pointer in
    /// user data 0-1, a T# at +0x20, an S# at +0x40, a V# at +0x60 and a
    /// data load of 2 dwords at +0x80.
    #[test]
    fn writes_loads_buffers_and_handles() {
        let p = Ptr::User(0);
        let at = |o: u32| (0..8).map(|k| Prov::Mem(p.clone(), o + 4 * k)).collect::<Vec<_>>();
        let mut plan = Plan::default();
        plan.resources.push(res(ResKind::Image, at(0x20)));
        plan.resources.push(res(ResKind::Sampler, at(0x40)[..4].to_vec()));
        plan.resources.push(res(ResKind::Buffer, at(0x60)[..4].to_vec()));
        plan.loads.push(ScalarLoad { ptr: p.clone(), offset: 0x80, dwords: 2 });
        let spec = spec(vec![
            tl::ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
            tl::ResSpec::Sampler,
            tl::ResSpec::Buffer { format: 0, dst_sel: 0 },
        ]);
        let layout = tl::native::layout(&[], &plan, &spec).unwrap();
        let w = Writer::new(&plan, &spec, &layout);
        let table = 0x12_3400_0000u64;
        let mut m = HashMap::new();
        let t: [u32; 8] = [0x1234_5600, 0x0010_0012, 0x7FF, 0x9000_0000, 0, 0, 0, 0];
        let s: [u32; 4] = [0x51, 0x52, 0x53, 0x54];
        let v: [u32; 4] = [0x8000_0002, 0x0010_0013, 16, 0x3000_0000];
        for k in 0..8 {
            m.insert(table + 0x20 + 4 * k, t[k as usize]);
        }
        for k in 0..4 {
            m.insert(table + 0x40 + 4 * k, s[k as usize]);
            m.insert(table + 0x60 + 4 * k, v[k as usize]);
        }
        m.insert(table + 0x80, 7);
        m.insert(table + 0x84, 8);
        let mut mem = Mem(m);
        let mut reg = Reg::default();
        let mut out = vec![0xFFFF_FFFF; w.dwords()];
        let user = [table as u32, (table >> 32) as u32, 99];
        let o = w.write(&user, 0x10_0888_0000, &mut mem, &mut reg, &mut out).unwrap();
        assert_eq!(o, Outcome { read: 2 + 8 + 4 + 4, unread: 0, unresolved: 0, unplaced: 0, table_long: 0, table_long_base: 0, not_images: 0, guarded: 0 });
        assert_eq!(&out[..3], &user);
        let lo = tl::load_offsets(&plan)[0] as usize;
        assert_eq!(&out[lo..lo + 2], &[7, 8]);
        // The buffer: base 0x13_8000_0002 (bias 2), stride 16, 16 records,
        // raw range check (oob 3): no index limit.
        let ri = (tl::res_info_offset(&plan) + 2 * tl::RES_INFO_DWORDS) as usize;
        assert_eq!(&out[ri..ri + 4], &[2, 16, 256, u32::MAX]);
        let ai = (tl::addr_info_offset(&plan) + tl::ADDR_HEADER_DWORDS + 2 * tl::ADDR_INFO_DWORDS) as usize;
        let va = 0xD000_0000_0000u64 + (0x13_8000_0000 - 0x10_0000_0000);
        assert_eq!(&out[ai..ai + 4], &[va as u32, (va >> 32) as u32, 260, u32::MAX]);
        // Handles: the image's index, the sampler's two.
        let hi = layout.handles.iter().find(|h| h.resource == 0).unwrap().at as usize;
        let hs = layout.handles.iter().find(|h| h.resource == 1).unwrap().at as usize;
        assert_eq!(out[hi], 101);
        assert_eq!(&out[hs..hs + 2], &[201, 202]);
        assert_eq!(reg.images[0].0, t);
        assert_eq!(reg.samplers, vec![(s, false), (s, true)]);
        // The program's address, the zero page.
        let cb = tl::code_base_offset(&plan) as usize;
        assert_eq!(&out[cb..cb + 2], &[0x0888_0000, 0x10]);
        let ab = tl::addr_info_offset(&plan) as usize;
        assert_eq!(&out[ab..ab + 2], &[0, 0xD100]);
    }

    /// An image read only under a flag of a word the program reads on the GPU (`gpu_load`, as the
    /// particle program's): left out where the flag is off, its T# not registered, and kept where
    /// it is on.
    #[test]
    fn guard_reads_a_gpu_load() {
        let p = Ptr::User(0);
        let at = |o: u32| (0..8).map(|k| Prov::Mem(p.clone(), o + 4 * k)).collect::<Vec<_>>();
        let mut plan = Plan::default();
        plan.resources.push(res(ResKind::Image, at(0x20)));
        plan.loads.push(ScalarLoad { ptr: p.clone(), offset: 0x80, dwords: 1 });
        plan.load_data.push(true);
        let mut spec = spec(vec![tl::ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }]);
        spec.gpu_loads = 1;
        let layout = tl::native::layout(&[], &plan, &spec).unwrap();
        let mut w = Writer::new(&plan, &spec, &layout);
        assert!(w.gpu_load(0));
        w.guards = vec![vec![crate::guards::Guard { load: 0, dword: 0, mask: 0x400, value: 0, eq: false }]];
        let table = 0x12_3400_0000u64;
        let t: [u32; 8] = [0x1234_5600, 0x0010_0012, 0x7FF, 0x9000_0000, 0, 0, 0, 0];
        let hi = layout.handles.iter().find(|h| h.resource == 0).unwrap().at as usize;
        let user = [table as u32, (table >> 32) as u32];
        for (flag, index, guarded, images) in [(0u32, 0u32, 1u32, 0usize), (0x400, 101, 0, 1)] {
            let mut m = HashMap::new();
            for k in 0..8 {
                m.insert(table + 0x20 + 4 * k, t[k as usize]);
            }
            m.insert(table + 0x80, flag);
            let mut mem = Mem(m);
            let mut reg = Reg::default();
            let mut out = vec![0xFFFF_FFFF; w.dwords()];
            let o = w.write(&user, 0x10_0888_0000, &mut mem, &mut reg, &mut out).unwrap();
            assert_eq!((out[hi], o.guarded, reg.images.len()), (index, guarded, images), "flag {flag:#x}");
        }
    }

    #[test]
    fn counts_what_it_cannot_read() {
        let mut plan = Plan::default();
        plan.resources.push(res(ResKind::Buffer, vec![Prov::Unknown, Prov::User(1), Prov::User(2), Prov::User(3)]));
        plan.loads.push(ScalarLoad { ptr: Ptr::User(0), offset: 0, dwords: 1 });
        let spec = spec(vec![tl::ResSpec::Buffer { format: 0, dst_sel: 0 }]);
        let layout = tl::native::layout(&[], &plan, &spec).unwrap();
        let w = Writer::new(&plan, &spec, &layout);
        let mut mem = Mem(HashMap::new());
        let mut reg = Reg::default();
        let mut out = vec![0; w.dwords()];
        let o = w.write(&[0x1000, 0x10, 0, 0], 0, &mut mem, &mut reg, &mut out).unwrap();
        assert_eq!((o.unread, o.unresolved), (1, 1));
        // The unresolved buffer reads the zero page.
        let ai = (tl::addr_info_offset(&plan) + tl::ADDR_HEADER_DWORDS) as usize;
        assert_eq!(&out[ai..ai + 2], &[0, 0xD100]);
    }

    /// A run's member (`Writer::member`) is the record the whole writer writes for it: an item
    /// pointer in user data 0-1, the item's mesh block pointer at +0 (a read-only buffer's V# at
    /// its +0), the pass's block pointer at +8 (a written buffer's V# at its +0), and a load of 2
    /// dwords from the item at +0x10.
    #[test]
    fn member_is_the_whole_writers_record() {
        let item = Ptr::User(0);
        let mesh = Ptr::Mem(Box::new(item.clone()), 0);
        let pass = Ptr::Mem(Box::new(item.clone()), 8);
        let v4 = |p: &Ptr| (0..4).map(|k| Prov::Mem(p.clone(), 4 * k)).collect::<Vec<_>>();
        let mut plan = Plan::default();
        plan.resources.push(res(ResKind::Buffer, v4(&mesh)));
        let mut wr = res(ResKind::Buffer, v4(&pass));
        wr.written = true;
        plan.resources.push(wr);
        plan.loads.push(ScalarLoad { ptr: item.clone(), offset: 0x10, dwords: 2 });
        let spec = spec(vec![tl::ResSpec::Buffer { format: 0, dst_sel: 0 }, tl::ResSpec::Buffer { format: 0, dst_sel: 0 }]);
        let layout = tl::native::layout(&[], &plan, &spec).unwrap();
        let w = Writer::new(&plan, &spec, &layout);
        let mut m = HashMap::new();
        let mut put = |a: u64, v: &[u32]| {
            for (k, &x) in v.iter().enumerate() {
                m.insert(a + 4 * k as u64, x);
            }
        };
        let (mesh_x, mesh_y, pass_p, pass_q) = (0x13_0000_0000u64, 0x13_0100_0000u64, 0x13_0200_0000u64, 0x13_0300_0000u64);
        put(mesh_x, &[0x8000_0000, 0x0010_0013, 16, 0x3000_0000]);
        put(mesh_y, &[0x9000_0004, 0x0010_0013, 32, 0x3000_0000]);
        put(pass_p, &[0xA000_0000, 0x0010_0013, 8, 0x3000_0000]);
        put(pass_q, &[0xB000_0000, 0x0010_0013, 8, 0x3000_0000]);
        let items = 0x12_0000_0000u64;
        let item_at = |k: u64| items + 0x28 * k;
        for (k, (mesh, pass, a, b)) in [(mesh_x, pass_p, 11, 12), (mesh_x, pass_p, 21, 22), (mesh_y, pass_p, 31, 32), (mesh_x, pass_q, 41, 42)].into_iter().enumerate() {
            let at = item_at(k as u64);
            put(at, &[mesh as u32, (mesh >> 32) as u32, pass as u32, (pass >> 32) as u32, a, b]);
        }
        let mut mem = Mem(m);
        let mut reg = Reg::default();
        let code = 0x10_0888_0000u64;
        let user = |k: u64| [item_at(k) as u32, (item_at(k) >> 32) as u32, 5];
        let ua = user(0);
        let mut first = vec![0; w.dwords()];
        let mut fsrcs = Sources::default();
        let mut links = Vec::new();
        let fo = w.write_tpl(&ua, code, &mut mem, &mut reg, &mut first, &mut fsrcs, &mut links).unwrap();
        assert_eq!((fo.unread, fo.unresolved, fo.unplaced), (0, 0, 0));
        let mut vary = Vec::new();
        for (k, own_res) in [(1u64, 0usize), (2, 1)] {
            let ub = user(k);
            let mut whole = vec![0; w.dwords()];
            let mut wsrcs = Sources::default();
            w.write_ex(&ub, code, &mut mem, &mut reg, &mut whole, Some(&mut wsrcs)).unwrap();
            let mut out = vec![0xFFFF_FFFF; w.dwords()];
            let mut srcs = Sources::default();
            let mut parts = MemberParts::default();
            w.member(&ub, code, &mut mem, &mut reg, (&ua, &links, &first, &fsrcs), &mut out, &mut srcs, &mut parts, &mut vary, false).unwrap();
            assert_eq!(out, whole, "item {k}");
            assert_eq!((&srcs.ranges, &srcs.loads, &srcs.gpu, &srcs.images, &srcs.formats), (&wsrcs.ranges, &wsrcs.loads, &wsrcs.gpu, &wsrcs.images, &wsrcs.formats), "item {k}");
            assert_eq!(parts.res.len(), own_res, "item {k}");
            assert_eq!(parts.loads.len(), 1, "item {k}");
            // (Every word unlike the first's is in its own ranges.)
            for (d, (&x, &y)) in out.iter().zip(&first).enumerate() {
                if x != y {
                    assert!(parts.words.iter().any(|&(a, b)| a as usize <= d && d < b as usize), "item {k}: word {d} not its own");
                }
            }
        }
        let mut out = vec![0; w.dwords()];
        let mut srcs = Sources::default();
        let mut parts = MemberParts::default();
        assert_eq!(w.member(&user(3), code, &mut mem, &mut reg, (&ua, &links, &first, &fsrcs), &mut out, &mut srcs, &mut parts, &mut vary, false), Err(NotMember::Written));
        // (With `written` it is a member, its written buffer its own.)
        let mut whole = vec![0; w.dwords()];
        let mut wsrcs = Sources::default();
        w.write_ex(&user(3), code, &mut mem, &mut reg, &mut whole, Some(&mut wsrcs)).unwrap();
        w.member(&user(3), code, &mut mem, &mut reg, (&ua, &links, &first, &fsrcs), &mut out, &mut srcs, &mut parts, &mut vary, true).unwrap();
        assert_eq!(out, whole);
        assert_eq!(srcs.ranges, wsrcs.ranges);
        assert_eq!(parts.res, vec![1]);
    }
}
