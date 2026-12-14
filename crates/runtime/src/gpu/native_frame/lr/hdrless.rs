//! Piece lrrhdrless: the eboot's own compute programs, identified in a live replay by what the save and the store hold.
//!
//! In a live boot the game registers its executable's built-in compute programs itself, through `sceAgcCreateShader`: the shader object
//! lives in the executable's data and the code elsewhere, so no header follows the code (`gpu::direct::store::ebootset`, "the built-in
//! shader objects the game registers itself"). The engine then finds the program by the live registry (`compute::AgcRegistry`): the
//! program address, its size and a registration number. The live replay's registrations (`regfeed`) are made from headers laid out after
//! code, and the saved blocks hold the code of an eboot program but not its object (measured on the saves: no block holds a registered
//! shader object whose code pointer names such a program). So a dispatch on one is `Lookup::Absent`, refused `cs_pgm_unregistered`.
//!
//! What the save and the store can say of such a program, and nothing more:
//!
//! 1. [`pre_pass`]: the one reader-only walk of the frame (the walk `regfeed::pre_pass` makes; this one also keeps what that walk drops)
//!    lists the programs a dispatch ran that no header names, each read from the saved blocks to its `s_endpgm` exactly as
//!    `SavedRegistry::find_headerless` reads it (4 reads of 128, 512, 2048, 8192 words): its address, its bytes, its content hash
//!    (`compute::content_hash`, the id a store holds a program under) and how many dispatches ran it.
//! 2. The checked feed compares every instruction with the installed store forms and checks the registers
//!    and packet for each dispatch at that address. Detached objects need independent module evidence.
//!    [`Feed::feed`] registers the proven program under its address with the size its
//!    words span, through the HLE's own registration call (`agc::register_saved_shader`) over an object image made of the fields that call
//!    reads (magic, version, type 0, the program register pair, the code size), all from the dispatch's own program address and the
//!    words read. The live registry then answers as it does for the game's registration: the engine reads and hashes the same words
//!    (`compute::hash_program` reads the registered size, decodes to the last instruction and hashes those words, as step 1 does).
//!    A program the store does not hold, or whose words cannot be read, is not registered: it stays `cs_pgm_unregistered`, counted by
//!    the engine per dispatch and by the report per program.
//!
//! Cost: replay start and the carry between frames only. The walk is the pre-pass's own (one composite hook: one `lookup` per dispatch,
//! a cache hit after the pre-pass's own), plus up to 8192 words and a map table read per distinct headerless address and frame, and
//! one registry insert per newly identified program. Nothing runs per frame, draw or dispatch afterwards: the engine's lookups are the
//! registry's own.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use parking_lot::Mutex;

use crate::gpu::native_pass::direct::store::compute::{ReplayDispatch, ReplayExecutable, ReplayForms, replay_program_extent};
use crate::gpu::native_frame::compute::{self, content_hash, Lookup, ProgramRegistry, ReplayKey};
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::issue::arena::LiveTable;
use crate::gpu::native_frame::lr::regfeed::{self, AskRegistry};
use crate::gpu::native_frame::reader::{self, CommandCtx, CommandHook};
use crate::gpu::native_frame::{regs::Space, savefmt};
use crate::hle::libs::agc;
use crate::hle::libs::agc_cmd::op;

/// The word counts a headerless program is read with, as `SavedRegistry::find_headerless` reads it: the first that holds an `s_endpgm`.
const READ_WORDS: [u64; 4] = [128, 512, 2048, 8192];

/// The refusal names of this file.
pub mod refusal {
    /// The program's words are not all inside the frame's listed blocks, hold no `s_endpgm` within the longest read, or do not decode.
    pub const UNREAD: &str = "headerless_program_unread";
    /// No matching store key proven for the saved code and its backing.
    pub const NOT_IN_STORE: &str = "headerless_not_in_store";
    /// A program registered at an address earlier in the session has other words now and the store does not hold the new ones: the registry
    /// cannot take a registration back, so the old one would answer for the new words.
    pub const CODE_CHANGED: &str = "headerless_code_changed";
}

/// One compute program the frame dispatches that no header laid out after its code names, read to its end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Headerless {
    /// The program's address (the dispatch's COMPUTE_PGM registers).
    pub code: u64,
    /// Bytes from the program's address to the end of its last instruction (`compute::program_extent`).
    pub bytes: usize,
    /// The content hash of those words (`compute::content_hash`).
    pub hash: u64,
    words: Vec<u32>,
    /// The frame independently proves stable, read-only module backing for the entire code.
    module: bool,
    /// The original executable and this older capture independently agree on the code.
    executable: bool,
    /// A missing register or packet field cannot select a prepared form.
    configs: BTreeSet<Option<ReplayDispatch>>,
    /// Dispatches of the frame that ran it (direct and indirect).
    pub dispatches: u64,
}

/// A headerless program whose words could not be read (`refusal::UNREAD`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unread {
    pub code: u64,
    pub dispatches: u64,
}

/// What one frame's pre-pass found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FramePrograms {
    /// The (header, code) pairs of the programs a header names (`regfeed::pre_pass`'s list).
    pub pairs: Vec<(u64, u64)>,
    /// The programs no header names, read, by address.
    pub headerless: Vec<Headerless>,
    /// Those no header names and whose words could not be read, by address.
    pub unread: Vec<Unread>,
}

impl Headerless {
    pub(crate) fn held_by(&self, store: &HashSet<ReplayKey>) -> bool {
        store.contains(&ReplayKey::Registers(self.hash))
            || self.module && store.contains(&ReplayKey::ReadOnlyModule { hash: self.hash, bytes: self.bytes })
    }

    fn held_by_prepared(&self, forms: &ReplayForms) -> bool {
        !self.configs.is_empty() && self.configs.iter().all(|config| {
            config.is_some_and(|config| forms.holds(self.hash, &self.words, self.module || self.executable, config))
        })
    }
}

/// An executable's GPU code can be in its read-only data segment. CPU execute
/// permission is neither required nor sufficient. A change or a gap is no proof.
fn stable_module(host: &FileHost, code: u64, bytes: usize) -> bool {
    use crate::mem::{PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE, VmaKind};
    let Some(end) = code.checked_add(bytes as u64) else { return false };
    let frame = host.frame();
    let Some(meta) = host.save().meta.maps.get(frame).and_then(Option::as_ref).filter(|m| m.changes_known) else { return false };
    let mut generation = meta.gen0;
    for &(next, lo, hi) in host.replay_map_changes(frame) {
        if generation.checked_add(1) != Some(next) || (lo < end && hi > code) {
            return false;
        }
        generation = next;
    }
    if generation != meta.gen1 {
        return false;
    }
    let Ok(Some(maps)) = host.save().maps(frame) else { return false };
    let i = maps.partition_point(|m| m.end() <= code);
    maps.get(i).is_some_and(|m| {
        m.start <= code && end <= m.end() && m.kind == VmaKind::Module.code() && m.flags == 0
            && m.prot & (PROT_CPU_READ | PROT_GPU_READ | PROT_CPU_WRITE | PROT_GPU_WRITE) == (PROT_CPU_READ | PROT_GPU_READ)
    })
}

/// Old saves have no map table. The executable establishes where the game's
/// own code places the object and its instructions. A complete CPU write log
/// must also leave those pages alone, including writable ELF segments.
struct LegacyWrites {
    cpu_pages: Vec<u64>,
    gpu_ranges: Vec<(u64, u64)>,
}

impl LegacyWrites {
    fn read(save: &Save, frame: usize) -> Option<Self> {
        if save.meta.maps.get(frame)?.is_some() || !save.meta.mapchg.get(frame)?.is_empty()
            || !save.meta.map_changes.get(frame)?.is_empty()
        {
            return None;
        }
        let meta = std::fs::read_to_string(save.dir.join("meta.txt")).ok()?;
        let line = format!("frame.{frame}.cpuw=cpuw-{frame}.pages pages=");
        let (pages, failed) = meta.lines().find_map(|s| s.strip_prefix(&line))?.split_once(" failed_takes=")?;
        let count = pages.parse::<usize>().ok()?;
        if failed.parse::<u64>().ok()? != 0 {
            return None;
        }
        let cpu_pages = savefmt::read_cpuw_pages(&save.dir, frame).ok()?;
        if cpu_pages.len() != count || cpu_pages.iter().any(|page| page % 4096 != 0)
            || cpu_pages.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return None;
        }
        Some(Self { cpu_pages, gpu_ranges: save.gpu_writes(frame).ok()?.unwrap_or_default() })
    }

    fn unchanged(&self, code: u64, bytes: usize) -> bool {
        let Some(end) = code.checked_add(bytes as u64) else { return false };
        let page = code & !4095;
        let cpu = self.cpu_pages.partition_point(|&start| start < page);
        let gpu = self.gpu_ranges.partition_point(|&(_, stop)| stop <= code);
        !self.cpu_pages.get(cpu).is_some_and(|&start| start < end)
            && !self.gpu_ranges.get(gpu).is_some_and(|&(start, _)| start < end)
    }
}

fn dispatch_config(c: &CommandCtx<'_>) -> Option<ReplayDispatch> {
    use compute::{REG_NUM_THREAD_X, REG_PGM_LO, REG_RSRC1, REG_RSRC2};
    let packet = reader::decide_dispatch_packet(
        &mut rdna::seal::Evaluation::off(),
        c.opcode == op::DISPATCH_INDIRECT, c.predicated, c.payload.len() as u64,
        &|index| c.payload[index as usize], c.bases_unknown, c.dispatch_indirect_base,
    );
    let canonical = compute::whole_launch(&packet, c.regs);
    let (packet, regs) = canonical.as_ref().map_or((&packet, c.regs), |(packet, regs)| (packet, regs));
    let packet = packet.as_ref().ok()?;
    if compute::initiator_refusal(packet.initiator).is_some() || compute::partial_tg_en_without_counts(packet.initiator, regs) {
        return None;
    }
    if ![REG_PGM_LO, REG_PGM_LO + 1, REG_RSRC1, REG_RSRC2, REG_NUM_THREAD_X, REG_NUM_THREAD_X + 1, REG_NUM_THREAD_X + 2]
        .into_iter().all(|r| regs.proven(Space::Sh, r))
    {
        return None;
    }
    let header = compute::DispatchHeader::read(regs).ok()?;
    if header.local.contains(&0) {
        return None;
    }
    Some(ReplayDispatch {
        wave64: packet.initiator & compute::INITIATOR_W32 == 0,
        rsrc1: regs.get(Space::Sh, REG_RSRC1),
        rsrc2: header.rsrc2,
        local: header.local,
        needs_partial_tail: regs.tail.counts != [0; 3] || regs.tail.indirect_dims,
    })
}

/// One exact read per attempted extent, once per distinct address and frame. Never
/// hash synthetic zeroes from a hole. A complete decode must end inside the read.
pub(crate) fn read_program(host: &FileHost, table: &LiveTable, code: u64) -> Option<Headerless> {
    let mut raw = Vec::new();
    let read = |count: u64, raw: &mut Vec<u8>| {
        if !code.checked_add(4 * count).is_some_and(|end| table.is_live(code, end)) {
            return false;
        }
        raw.resize(4 * count as usize, 0);
        host.read_saved_exact(code, raw).is_ok()
    };
    let mut previous = 0;
    for limit in READ_WORDS {
        let full = read(limit, &mut raw);
        if !full {
            // Code may end immediately before an absent byte. Find its exact
            // readable prefix without extending the shader through that hole.
            let (mut lo, mut hi) = (previous, limit);
            while hi - lo > 1 {
                let mid = lo + (hi - lo) / 2;
                if read(mid, &mut raw) { lo = mid; } else { hi = mid; }
            }
            if lo == previous || !read(lo, &mut raw) {
                return None;
            }
        }
        let mut words: Vec<_> = raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        if let Some(n) = replay_program_extent(&words) {
            words.truncate(n);
            let bytes = 4 * n;
            return Some(Headerless {
                code, bytes, hash: content_hash(&words), words, module: stable_module(host, code, bytes),
                executable: false, configs: BTreeSet::new(), dispatches: 0,
            });
        }
        if !full {
            return None;
        }
        previous = limit;
    }
    None
}

/// Dispatches by program address and the program read (None: unread).
type Counted = BTreeMap<u64, (u64, Option<Headerless>)>;

/// The pre-pass's hook (`regfeed::AskRegistry`: the lookups that find the headers) that also counts the dispatches the lookups find no
/// header for, reading each such program once.
struct Ask {
    inner: AskRegistry,
    host: Arc<FileHost>,
    table: Arc<LiveTable>,
    counted: Arc<Mutex<Counted>>,
    executable: Option<Arc<ReplayExecutable>>,
    legacy_writes: Option<Arc<LegacyWrites>>,
}

impl CommandHook for Ask {
    fn command(&mut self, c: &CommandCtx) {
        self.inner.command(c);
        if !matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            return;
        }
        let addr = compute::program_address(c.regs);
        if addr == 0 || self.inner.registry.lookup(addr) != Lookup::Absent {
            return;
        }
        let mut counted = self.counted.lock();
        let e = counted.entry(addr).or_insert_with(|| {
            let program = read_program(&self.host, &self.table, addr).map(|mut program| {
                program.executable = self.executable.as_ref().is_some_and(|exe| exe.matches(addr, &program.words))
                    && self.legacy_writes.as_ref().is_some_and(|log| log.unchanged(addr, program.bytes));
                program
            });
            (0, program)
        });
        e.0 += 1;
        if let Some(program) = &mut e.1 {
            program.configs.insert(dispatch_config(c));
        }
    }
}

/// What frame `frame` runs, for the registrations: the header pairs (as `regfeed::pre_pass`) and the programs no header names. Reader-only:
/// no device, nothing drawn. Errors are the save's.
pub fn pre_pass(save: &Arc<Save>, frame: usize) -> Result<FramePrograms, String> {
    pre_pass_with_executable(save, frame, None)
}

/// The original executable of the game folder the running process mounted as `/app0` (a saved player), read once it exists. None: no
/// folder, a game on its archive, or no readable `eboot.bin`; a save with no kernel map table then keeps its executable compute programs
/// unregistered by name (`headerless_not_in_store`), never guessed.
pub(crate) fn mounted_executable() -> Option<Arc<ReplayExecutable>> {
    static KEPT: Mutex<Option<Arc<ReplayExecutable>>> = Mutex::new(None);
    let mut kept = KEPT.lock();
    if kept.is_none() {
        let found = crate::hle::kernel::fs::resolve("/app0/eboot.bin")?;
        let folder = found.zar.is_none().then(|| found.candidates.iter().find(|p| p.is_file())).flatten()?.parent()?.to_path_buf();
        *kept = executable_in(&folder);
    }
    kept.clone()
}

/// The original executable of the game folder `folder` (`<folder>/eboot.bin`, read once per folder). None: it is missing or unreadable.
pub(crate) fn executable_in(folder: &std::path::Path) -> Option<Arc<ReplayExecutable>> {
    ReplayExecutable::read(folder).ok().map(Arc::new)
}

/// Walk the recorded dispatches using an untouched view of the captured code.
/// The original game executable is optional when the save has kernel map evidence.
pub(crate) fn pre_pass_with_executable(save: &Arc<Save>, frame: usize, executable: Option<Arc<ReplayExecutable>>) -> Result<FramePrograms, String> {
    let counted = Arc::new(Mutex::new(Counted::new()));
    let code_host = Arc::new(FileHost::new(save.clone(), frame)?);
    let legacy_writes = executable.as_ref().and_then(|_| LegacyWrites::read(save, frame)).map(Arc::new);
    let walk = regfeed::walk_frame(save, frame, &|w| {
        Box::new(Ask {
            inner: AskRegistry { registry: w.registry.clone() }, host: code_host.clone(), table: w.table.clone(),
            counted: counted.clone(), executable: executable.clone(), legacy_writes: legacy_writes.clone(),
        })
    })?;
    let mut out = FramePrograms { pairs: walk.registry.found(), ..FramePrograms::default() };
    for (code, (dispatches, read)) in std::mem::take(&mut *counted.lock()) {
        match read {
            Some(program) => out.headerless.push(Headerless { dispatches, ..program }),
            None => out.unread.push(Unread { code, dispatches }),
        }
    }
    Ok(out)
}

/// The shader object image `agc::register_saved_shader` reads, made of the program: the fields that call reads and nothing else
/// (`agc::shader`: magic and version at 0 and 4, the SH register array's pointer, the code size, the stage type 0 for compute and the
/// register count; the pair COMPUTE_PGM_LO and HI is the program address).
#[repr(C, align(8))]
struct Image([u8; 0x100]);

impl Image {
    /// The offset of the register array in the image.
    const REGS: usize = 0x80;

    fn of(code: u64, bytes: u32) -> Box<Image> {
        use agc::shader::*;
        let mut img = Box::new(Image([0; 0x100]));
        let base = img.0.as_ptr() as u64;
        let mut put = |at: usize, v: &[u8]| img.0[at..at + v.len()].copy_from_slice(v);
        put(0, &MAGIC.to_le_bytes());
        put(4, &VERSION.to_le_bytes());
        put(SH_REGS as usize, &(base + Self::REGS as u64).to_le_bytes());
        put(SHADER_SIZE as usize, &bytes.to_le_bytes());
        put(TYPE as usize, &[0]);
        put(NUM_SH as usize, &[2]);
        let lo = program_register(0).expect("compute has a program register");
        put(Self::REGS, &lo.to_le_bytes());
        put(Self::REGS + 4, &((code >> 8) as u32).to_le_bytes());
        put(Self::REGS + 8, &(lo + 1).to_le_bytes());
        put(Self::REGS + 12, &((code >> 40) as u32 & 0xFF).to_le_bytes());
        img
    }

    fn address(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

/// Registers one headerless program under its address with the size its words span, through the HLE's registration call. The call's own
/// refusal names pass; an address other than `code` (it reads the program from the pair, which holds `code`) is `program_address_differs`.
pub fn register_one(p: &Headerless) -> Result<(), &'static str> {
    let img = Image::of(p.code, p.bytes as u32);
    match agc::register_saved_shader(img.address(), p.code) {
        Ok(addr) if addr == p.code => Ok(()),
        Ok(_) => Err("program_address_differs"),
        Err(name) => Err(name),
    }
}

/// What one frame's feed did, by program.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FeedReport {
    /// Registered now (new, or replacing words the store holds).
    pub registered: usize,
    /// Registered earlier with these words.
    pub kept: usize,
    /// Left unregistered, by name: (code address, dispatches in the frame).
    pub refused: BTreeMap<&'static str, Vec<(u64, u64)>>,
}

impl FeedReport {
    /// One line for the replay's report.
    pub fn line(&self) -> String {
        let refused: Vec<String> = self.refused.iter().map(|(n, v)| format!("{n} {} ({} dispatches)", v.len(), v.iter().map(|x| x.1).sum::<u64>())).collect();
        format!("headerless programs: {} registered, {} already, left unregistered: {}", self.registered, self.kept, if refused.is_empty() { "none".to_string() } else { refused.join(", ") })
    }
}

/// An earlier registration is no longer proven. The words may also be unreadable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Changed {
    pub code: u64,
    pub was: u64,
    pub now: Option<u64>,
}

/// The session's headerless registrations and the saved store keys.
pub struct Feed {
    store: Store,
    registered: BTreeMap<u64, (u64, Vec<u32>)>,
}

enum Store {
    Keys(HashSet<ReplayKey>),
    Prepared(ReplayForms),
}

impl Feed {
    pub fn new(store: &[ReplayKey]) -> Feed {
        Feed { store: Store::Keys(store.iter().copied().collect()), registered: BTreeMap::new() }
    }

    pub(crate) fn with_prepared(forms: ReplayForms) -> Feed {
        Feed { store: Store::Prepared(forms), registered: BTreeMap::new() }
    }

    /// Registers what `frame` ran that no header names, as far as the store holds it. A refusal of the registration call itself is counted
    /// under the call's name.
    pub fn feed(&mut self, frame: &FramePrograms) -> Result<FeedReport, Changed> {
        let mut report = FeedReport::default();
        for u in &frame.unread {
            if let Some(&(was, _)) = self.registered.get(&u.code) {
                return Err(Changed { code: u.code, was, now: None });
            }
            report.refused.entry(refusal::UNREAD).or_default().push((u.code, u.dispatches));
        }
        for p in &frame.headerless {
            let earlier = self.registered.get(&p.code);
            let held = match &self.store {
                Store::Keys(keys) => p.held_by(keys),
                Store::Prepared(forms) => p.held_by_prepared(forms),
            };
            if !held {
                if let Some(&(was, _)) = earlier {
                    return Err(Changed { code: p.code, was, now: Some(p.hash) });
                }
                report.refused.entry(refusal::NOT_IN_STORE).or_default().push((p.code, p.dispatches));
                continue;
            }
            if earlier.is_some_and(|(hash, words)| *hash == p.hash && *words == p.words) {
                report.kept += 1;
                continue;
            }
            match register_one(p) {
                Ok(()) => {
                    self.registered.insert(p.code, (p.hash, p.words.clone()));
                    report.registered += 1;
                }
                Err(name) => {
                    if let Some(&(was, _)) = earlier {
                        return Err(Changed { code: p.code, was, now: Some(p.hash) });
                    }
                    report.refused.entry(name).or_default().push((p.code, p.dispatches));
                }
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReplayKey::Registers;
    use crate::gpu::native_frame::compute::ComputeBook;
    use crate::gpu::native_frame::compute::AgcRegistry;
    use crate::gpu::native_frame::file_host::testsave::{display, temp_dir, write, Deflate, TestFrame};
    use crate::gpu::native_frame::trace;
    use agc::shader::*;

    const END: u32 = 0xBF81_0000;
    const NOP: u32 = 0xBF80_0000;

    fn put(mem: &mut [u8], base: u64, at: u64, bytes: &[u8]) {
        let o = (at - base) as usize;
        mem[o..o + bytes.len()].copy_from_slice(bytes);
    }

    fn words(mem: &mut [u8], base: u64, at: u64, w: &[u32]) {
        for (i, x) in w.iter().enumerate() {
            put(mem, base, at + 4 * i as u64, &x.to_le_bytes());
        }
    }

    /// A compute header at `h` after the code at `code` (`code_bytes` long), its register pair at `h + 0x60`.
    fn put_header(mem: &mut [u8], base: u64, h: u64, code: u64, code_bytes: u32) {
        put(mem, base, h, &MAGIC.to_le_bytes());
        put(mem, base, h + 4, &VERSION.to_le_bytes());
        put(mem, base, h + SH_REGS, &(h + 0x60).to_le_bytes());
        put(mem, base, h + SHADER_SIZE, &code_bytes.to_le_bytes());
        put(mem, base, h + TYPE, &[0]);
        put(mem, base, h + NUM_SH, &[2]);
        put(mem, base, h + 0x60, &0x20Cu32.to_le_bytes());
        put(mem, base, h + 0x64, &((code >> 8) as u32).to_le_bytes());
        put(mem, base, h + 0x68, &0x20Du32.to_le_bytes());
        put(mem, base, h + 0x6C, &((code >> 40) as u32 & 0xFF).to_le_bytes());
    }

    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }

    fn set_sh(program: u64) -> Vec<u32> {
        pkt(op::SET_SH_REG, &[0x20C, (program >> 8) as u32, (program >> 40) as u32 & 0xFF])
    }

    fn direct() -> Vec<u32> {
        pkt(op::DISPATCH_DIRECT, &[4, 1, 1, 1])
    }

    fn trace_of(base: u64, cmds: &[u32]) -> Vec<u8> {
        let buf = trace::SharedBuf::default();
        let w = trace::TraceWriter::with_writer(Box::new(buf.clone())).unwrap();
        w.set_active(true);
        w.record(0x50, trace::KIND_SUBMISSION_START, 1, &[]);
        w.record(0x50, trace::KIND_SUBMISSION_BUFFER, base, cmds);
        w.set_active(false);
        let bytes = buf.0.lock().clone();
        bytes
    }

    /// A one frame save: 64 KiB at `base` filled by `fill`, run by the compute queue's commands `cmds` (placed after the block).
    fn save_of(tag: &str, base: u64, fill: impl FnOnce(&mut [u8]), cmds: Vec<u32>) -> Arc<Save> {
        let mut mem = vec![0u8; 0x1_0000];
        fill(&mut mem);
        let trace = trace_of(base + 0x1_0000, &cmds);
        let dir = temp_dir(tag);
        write(&dir, "hdrless", &[TestFrame { flip: 1, display: display(), trace, blocks: vec![(base, mem)] }], Deflate::Zlib);
        Arc::new(Save::open(&dir).unwrap())
    }

    /// The program words of E (one s_endpgm) and F (two words: an s_nop and the s_endpgm).
    const E_WORDS: [u32; 1] = [END];
    const F_WORDS: [u32; 2] = [NOP, END];

    fn example(code: u64, words: &[u32], dispatches: u64) -> Headerless {
        Headerless {
            code, words: words.into(), bytes: std::mem::size_of_val(words), hash: content_hash(words),
            configs: BTreeSet::from([None]), module: false, executable: false, dispatches,
        }
    }

    /// Programs: A with a header after it (+0x0, header +0x100), headerless E (+0x2000), headerless F (+0x3000); G no end within 8192 words
    /// (+0x4000, nops to the block's end... 0x4000 + 0x8000 stays inside); one program at +0x8_0000 outside the saved block.
    fn mixed(base: u64) -> Arc<Save> {
        let cmds = [
            set_sh(base), direct(),
            set_sh(base + 0x2000), direct(), direct(),
            set_sh(base + 0x3000), direct(),
            set_sh(base + 0x4000), direct(),
            set_sh(base + 0x8_0000), direct(),
            set_sh(0), direct(),
            set_sh(base + 0x2000), pkt(op::DISPATCH_INDIRECT, &[0x1_0000, 0, 1]),
        ]
        .concat();
        save_of("hdrless-mixed", base, |mem| {
            put_header(mem, base, base + 0x100, base, 0x100);
            words(mem, base, base + 0x2000, &E_WORDS);
            words(mem, base, base + 0x3000, &F_WORDS);
            let nops = vec![NOP; 0x8000 / 4];
            words(mem, base, base + 0x4000, &nops);
        }, cmds)
    }

    #[test]
    fn the_pre_pass_lists_the_programs_no_header_names_with_their_words_and_dispatches() {
        let base = 0x4_1000_0000;
        let save = mixed(base);
        let found = pre_pass(&save, 0).expect("the frame walks");
        // The header pair of A, exactly what regfeed's own pre-pass lists (must change nothing for headered programs).
        assert_eq!(found.pairs, vec![(base + 0x100, base)]);
        assert_eq!(found.pairs, regfeed::pre_pass(&save, 0).unwrap());
        // E ran twice direct and once indirect; F once. A is not listed, and neither is the dispatch with program address 0.
        let want = vec![
            example(base + 0x2000, &E_WORDS, 3),
            example(base + 0x3000, &F_WORDS, 1),
        ];
        assert_eq!(found.headerless, want);
        // G (no s_endpgm in the longest read) and the program outside the block are unread, by address, with their dispatches.
        assert_eq!(found.unread, vec![Unread { code: base + 0x4000, dispatches: 1 }, Unread { code: base + 0x8_0000, dispatches: 1 }]);
    }

    #[test]
    fn a_frame_of_headered_programs_alone_has_no_headerless_program() {
        // Must change nothing: only A and its header.
        let base = 0x4_1100_0000;
        let save = save_of("hdrless-headered", base, |mem| put_header(mem, base, base + 0x100, base, 0x100), [set_sh(base), direct(), direct()].concat());
        let found = pre_pass(&save, 0).unwrap();
        assert_eq!((found.pairs, found.headerless, found.unread), (vec![(base + 0x100, base)], vec![], vec![]));
        assert!(pre_pass(&save, 1).is_err(), "a frame the save does not have is the save's error");
    }

    #[test]
    fn a_program_the_store_holds_is_registered_and_the_engine_hashes_it_as_the_game_registered_one() {
        let base = 0x4_1200_0000;
        let save = mixed(base);
        let found = pre_pass(&save, 0).unwrap();
        // The store holds E's words (built from registers) and not F's.
        let mut feed = Feed::new(&[Registers(content_hash(&E_WORDS)), Registers(0x1234)]);
        let report = feed.feed(&found).unwrap();
        assert_eq!((report.registered, report.kept), (1, 0));
        let want: BTreeMap<&'static str, Vec<(u64, u64)>> =
            [(refusal::NOT_IN_STORE, vec![(base + 0x3000, 1)]), (refusal::UNREAD, vec![(base + 0x4000, 1), (base + 0x8_0000, 1)])].into_iter().collect();
        assert_eq!(report.refused, want);
        // The live registry answers for E with the size its words span, and for F, G and the one outside the block not at all.
        assert!(matches!(AgcRegistry.lookup(base + 0x2000), Lookup::Registered { size: 4, .. }));
        for off in [0x3000u64, 0x4000, 0x8_0000, 0] {
            assert_eq!(AgcRegistry.lookup(base + off), Lookup::Absent, "{off:#x}");
        }
        // The engine's own lookup (compute's book over the live registry) gives E the id of its words, and F stays unregistered.
        let host = FileHost::new(save, 0).unwrap();
        let mut book = ComputeBook::new(Arc::new(AgcRegistry));
        assert_eq!(book.identify(&host, base + 0x2000), Ok(content_hash(&E_WORDS)));
        assert_eq!(book.identify(&host, base + 0x3000), Err(compute::refusal::PGM_UNREGISTERED));
        // The line names the counts.
        assert_eq!(
            report.line(),
            "headerless programs: 1 registered, 0 already, left unregistered: headerless_not_in_store 1 (1 dispatches), headerless_program_unread 2 (2 dispatches)"
        );
    }

    #[test]
    fn a_program_registered_with_the_same_words_is_kept_and_the_header_found_program_is_left_to_regfeed() {
        let base = 0x4_1300_0000;
        let save = mixed(base);
        let found = pre_pass(&save, 0).unwrap();
        let mut feed = Feed::new(&[Registers(content_hash(&E_WORDS)), Registers(content_hash(&F_WORDS))]);
        assert_eq!(feed.feed(&found).map(|r| (r.registered, r.kept)), Ok((2, 0)));
        assert_eq!(feed.feed(&found).map(|r| (r.registered, r.kept)), Ok((0, 2)));
        // A has a header after it: this file registers nothing for it (regfeed registers it from the header).
        assert_eq!(AgcRegistry.lookup(base), Lookup::Absent);
        assert!(matches!(AgcRegistry.lookup(base + 0x3000), Lookup::Registered { size: 8, .. }));
    }

    #[test]
    fn words_that_change_at_a_registered_address_are_registered_again_if_the_store_holds_them_and_stop_otherwise() {
        let base = 0x4_1400_0000;
        let e = |hash, words: &[u32]| Headerless { hash, ..example(base, words, 1) };
        let frame = |p: Headerless| FramePrograms { headerless: vec![p], ..FramePrograms::default() };
        let (h1, h2, h3) = (content_hash(&E_WORDS), content_hash(&F_WORDS), 0xABCD);
        let mut feed = Feed::new(&[Registers(h1), Registers(h2)]);
        assert_eq!(feed.feed(&frame(e(h1, &E_WORDS))).map(|r| r.registered), Ok(1));
        let first = match AgcRegistry.lookup(base) {
            Lookup::Registered { number, size: 4 } => number,
            other => panic!("{other:?}"),
        };
        // New words the store holds: registered again (a new registration number, the new size).
        assert_eq!(feed.feed(&frame(e(h2, &F_WORDS))).map(|r| r.registered), Ok(1));
        assert!(matches!(AgcRegistry.lookup(base), Lookup::Registered { number, size: 8 } if number != first));
        // New words the store does not hold: the old registration would answer for them, so the session stops.
        assert_eq!(feed.feed(&frame(e(h3, &E_WORDS))), Err(Changed { code: base, was: h2, now: Some(h3) }));
    }

    #[test]
    fn saved_module_registration_needs_the_same_code_extent_and_read_only_backing_in_both_hosts() {
        use crate::gpu::native_frame::{issue::sched::SavedRegistry, savefmt};
        use crate::mem::{MapRec, VmaKind, PROT_CPU_READ, PROT_CPU_WRITE, PROT_GPU_READ, PROT_GPU_WRITE};
        let base = 0x4_1700_0000;
        let save = save_of("hdrless-module", base, |mem| words(mem, base, base, &F_WORDS), [set_sh(base), direct()].concat());
        let meta = save.dir.join("meta.txt");
        let text = std::fs::read_to_string(&meta).unwrap();
        std::fs::write(&meta, format!("{text}frame.0.maps=maps-0.bin records=1 gen=3..3 changes_known=1 cls=cls-0.bin\n")).unwrap();
        let hash = content_hash(&F_WORDS);
        let key = ReplayKey::ReadOnlyModule { hash, bytes: 8 };
        let record = MapRec { start: base, size: 0x10000, phys: 0, prot: PROT_CPU_READ | PROT_GPU_READ,
            mtype: 0, kind: VmaKind::Module.code(), flags: 0 };
        let read = |rec: MapRec, candidate: ReplayKey| {
            savefmt::write_maps(&save.dir, 0, &[rec]).unwrap();
            let s = Arc::new(Save::open(&save.dir).unwrap());
            let registry = SavedRegistry::new(Arc::new(FileHost::new(s.clone(), 0).unwrap()), Arc::new(regfeed::frame_table(&s, 0).unwrap()))
                .with_headerless(vec![candidate]);
            let found = pre_pass(&s, 0).unwrap();
            assert_eq!(found.headerless.len(), 1);
            (registry.lookup(base), found)
        };
        let mut feed = Feed::new(&[key]);
        for (rec, candidate) in [
            (MapRec { prot: record.prot | PROT_CPU_WRITE, ..record }, key),
            (MapRec { prot: record.prot | PROT_GPU_WRITE, ..record }, key),
            (MapRec { kind: VmaKind::Direct.code(), ..record }, key),
            (MapRec { size: 4, ..record }, key),
            (record, ReplayKey::ReadOnlyModule { hash, bytes: 4 }),
            (record, ReplayKey::ReadOnlyModule { hash: hash ^ 1, bytes: 8 }),
        ] {
            let (lookup, found) = read(rec, candidate);
            assert_eq!(lookup, Lookup::Absent);
            assert!(Feed::new(&[candidate]).feed(&found).unwrap().refused.contains_key(refusal::NOT_IN_STORE));
        }
        let intact = std::fs::read_to_string(&meta).unwrap();
        let gap = intact.replace("gen=3..3", "gen=7..9");
        std::fs::write(&meta, format!("{gap}mapchg.0.0=8 10000 14000\n")).unwrap();
        let (lookup, found) = read(record, key);
        assert_eq!(lookup, Lookup::Absent);
        assert!(feed.feed(&found).unwrap().refused.contains_key(refusal::NOT_IN_STORE));
        std::fs::write(&meta, intact).unwrap();
        let (lookup, found) = read(record, key);
        assert!(matches!(lookup, Lookup::Registered { size: 8, .. }));
        assert_eq!(feed.feed(&found).unwrap().registered, 1);
        assert_eq!(feed.feed(&found).unwrap().kept, 1);
        let unread = FramePrograms { unread: vec![Unread { code: base, dispatches: 1 }], ..FramePrograms::default() };
        assert_eq!(feed.feed(&unread), Err(Changed { code: base, was: hash, now: None }));
        let (_, lost) = read(MapRec { prot: record.prot | PROT_GPU_WRITE, ..record }, key);
        assert!(feed.feed(&lost).is_err(), "a stale registration would bypass the new refusal");
    }

    #[test]
    fn an_empty_store_registers_nothing_and_every_program_is_named() {
        let base = 0x4_1500_0000;
        let save = mixed(base);
        let found = pre_pass(&save, 0).unwrap();
        let report = Feed::new(&[]).feed(&found).unwrap();
        assert_eq!((report.registered, report.kept), (0, 0));
        assert_eq!(report.refused.get(refusal::NOT_IN_STORE).map(Vec::len), Some(2));
        for off in [0x2000u64, 0x3000] {
            assert_eq!(AgcRegistry.lookup(base + off), Lookup::Absent);
        }
        assert_eq!(FeedReport::default().line(), "headerless programs: 0 registered, 0 already, left unregistered: none");
    }

    #[test]
    fn j1_a_program_can_end_at_the_last_saved_word() {
        let base = 0x4_1800_0000;
        let code = base + 0xff00;
        let mut exact = [NOP; 64];
        exact[63] = END;
        let mut missing_end = exact;
        // s_mov_b32 s0, literal. The word with s_endpgm's bits is its immediate.
        missing_end[62] = 0xbe80_00ff;
        for (words_at_end, complete) in [(&exact, true), (&missing_end, false)] {
            let save = save_of("hdrless-boundary", base, |mem| words(mem, base, code, words_at_end), [set_sh(code), direct()].concat());
            let found = pre_pass(&save, 0).unwrap();
            if complete {
                assert_eq!(found.headerless, [example(code, words_at_end, 1)]);
                assert!(found.unread.is_empty());
            } else {
                assert!(found.headerless.is_empty());
                assert_eq!(found.unread, [Unread { code, dispatches: 1 }]);
            }
        }
    }

    /// The listing over a real save (`cargo test ... -- --ignored --nocapture`): `DS_HDRLESS_SAVE` names the save's folder. Prints, per
    /// frame, the programs no header names with their words' hash, bytes and dispatches. Reads the save only.
    #[test]
    #[ignore]
    fn listing_of_a_real_save() {
        let Ok(dir) = std::env::var("DS_HDRLESS_SAVE") else { return };
        let save = Arc::new(Save::open(std::path::Path::new(&dir)).unwrap());
        for frame in 0..save.meta.frames {
            let f = pre_pass(&save, frame).unwrap();
            let total: u64 = f.headerless.iter().map(|p| p.dispatches).sum::<u64>() + f.unread.iter().map(|p| p.dispatches).sum::<u64>();
            println!("LISTING frame {frame}: {} headerless programs, {} unread, {total} dispatches", f.headerless.len(), f.unread.len());
            for p in &f.headerless {
                println!("LISTING   code {:#x} bytes {} hash {:016x} dispatches {}", p.code, p.bytes, p.hash, p.dispatches);
            }
            for u in &f.unread {
                println!("LISTING   code {:#x} UNREAD dispatches {}", u.code, u.dispatches);
            }
        }
    }

    #[test]
    fn the_object_image_names_the_program_the_registration_call_reads() {
        // A program address with bits above 40 (the high register pair word), a size of one word and the largest read.
        for (code, bytes) in [(0x4_1600_0000u64, 4usize), (0x4_1600_1000, 4 * 8192), (0x12_3400_5600, 20)] {
            register_one(&Headerless { bytes, ..example(code, &[], 0) }).unwrap();
            assert!(matches!(AgcRegistry.lookup(code), Lookup::Registered { size, .. } if size == bytes), "{code:#x}");
        }
    }
}
