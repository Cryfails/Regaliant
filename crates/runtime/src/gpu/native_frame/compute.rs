//! Stage 2, lane G: compute dispatch, the readback programs first.
//!
//! Part 1 (counts, no GPU work): the reader identifies the compute program of every dispatch by its
//! registered content hash (the same value the old core keys programs by: the hash of the program's
//! words up to its last decoded instruction; ported here, not called) and counts, per program,
//! direct and indirect dispatches. Rows: `NFRAME CS ...` (see `render_rows`). A program that is not in
//! the game's shader-object registry counts under `cs_pgm_unregistered`.
//!
//! Part 2 (coded against STAGE2-CONTRACTS.md, no boot yet): `ComputeConsumer` turns a dispatch into a
//! native dispatch: program lookup in the native store, descriptor and buffer resolution through the
//! memory contract, then recording through the submit seam. Everything it cannot prove refuses by name
//! and is counted (owner decision Q5); nothing is guessed (G230). The seams it calls (`ComputeStore`,
//! `GuestMem`, `Completion`, `ResourceResolver`, `DispatchRecorder`) are small traits shaped as the
//! contracts name them; lanes F, M and S implement them and the merge swaps in their real types.
//!
//! No old-core function runs in this file: no `exec`, no program cache of the old front end, no
//! `precompile`, no `gfx_key`, no native-pass hand-back. The only outside reads are the Agc shader
//! registry (the game's own object registrations, in the HLE port) and the guest's memory through
//! `Host`.

use super::effects::Host;
use super::regs::{Regs, Space};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// Registers and names
// ---------------------------------------------------------------------------------------------

/// COMPUTE_PGM_LO (SH dword index; HI follows).
pub const REG_PGM_LO: u32 = 0x20C;
pub const REG_START_X: u32 = 0x204;
pub const REG_NUM_THREAD_X: u32 = 0x207;
pub const REG_RSRC2: u32 = 0x213;
pub const REG_USER_DATA: u32 = 0x240;
/// The most user-data dwords a compute program takes.
pub const MAX_USER_SGPRS: u32 = 16;
/// DISPATCH_INITIATOR bits the old core reads and acts on: USE_THREAD_DIMENSIONS (5) and CS_W32_EN (15).
/// Any other set bit is refused `initiator_bits_unknown` with the bits as detail.
pub const INITIATOR_USE_THREAD_DIMENSIONS: u32 = 1 << 5;
pub const INITIATOR_W32: u32 = 1 << 15;
pub const INITIATOR_KNOWN: u32 = INITIATOR_USE_THREAD_DIMENSIONS | INITIATOR_W32;

/// Refusal names of the dispatch path (stable: lane T's scorer matches them).
pub mod refusal {
    /// The program address is not a registered shader object.
    pub const PGM_UNREGISTERED: &str = "cs_pgm_unregistered";
    /// Registered, but its code is not mapped.
    pub const PGM_UNREADABLE: &str = "cs_pgm_unreadable";
    pub const PGM_UNDECODABLE: &str = "cs_pgm_undecodable";
    pub const PGM_EMPTY: &str = "cs_pgm_empty";
    /// The registration changed twice while it was read.
    pub const PGM_REGISTRATION_MOVED: &str = "cs_pgm_registration_moved";
    pub const PACKET_SHORT: &str = "dispatch_packet_short";
    pub const PREDICATION_UNPROVEN: &str = "predication_unproven";
    pub const STORE_MISS: &str = "store_miss";
    pub const INITIATOR_BITS_UNKNOWN: &str = "initiator_bits_unknown";
    pub const PARTIAL_GROUP: &str = "partial_group";
    pub const REGS_DIFFER_HEADER: &str = "cs_regs_differ_header";
    pub const USER_SGPR_OVER_16: &str = "user_sgpr_over_16";
    pub const DESC_BLOCK_GPU_WRITTEN: &str = "desc_block_gpu_written";
    pub const HIZ_SOURCE_UNPROVEN: &str = "hiz_source_unproven";
    pub const BUFFER_UNRESOLVED: &str = "buffer_unresolved";
    pub const IMAGE_UNRESOLVED: &str = "image_unresolved";
    pub const SAMPLER_UNRESOLVED: &str = "sampler_unresolved";
    /// The memory contract's answer while CPU writes are not found (contracts section 3).
    pub const CPU_WRITE_UNKNOWN: &str = "cpu_write_unknown";
}

/// The detail of a refusal name that has none.
pub const NO_DETAIL: u32 = u32::MAX;

// ---------------------------------------------------------------------------------------------
// The seven readback programs (DRAFT-S2-READBACK-COMPUTE section 1)
// ---------------------------------------------------------------------------------------------

/// P1 to P7: (mark, registered content hash, what the title's CPU reads from it). The hashes are the old
/// core's `shaders::program_hash` values, from the draft's table.
pub const READBACK: [(&str, u64, &str); 7] = [
    ("P1", 0x6825_ea61_efbc_0222, "copy kernel and cs_memset32: clears the count records"),
    ("P2", 0x4c2d_4165_2859_5ddd, "index cull: count dword"),
    ("P3", 0x2081_01c0_dbff_7558, "index cull, 16-bit indices"),
    ("P4", 0x7770_c704_a05d_223d, "index cull, larger box pad"),
    ("P5", 0xb6fd_993a_465b_22d9, "in CULL_CS, not disassembled"),
    ("P6", 0xd07c_c984_c342_6d63, "paired view masks, likely"),
    ("P7", 0x2e65_fac8_abdc_055b, "decal mask, likely"),
];

/// The readback mark (`P1` to `P7`) of a registered content hash.
pub fn readback_mark(hash: u64) -> Option<&'static str> {
    READBACK.iter().find(|r| r.1 == hash).map(|r| r.0)
}

/// P2 to P5 sample the Hi-Z pyramid (their resource 4), made by GPU work nobody has named (U2). Until a
/// native producer is proven they refuse `hiz_source_unproven`.
pub const HIZ_PROGRAMS: [&str; 4] = ["P2", "P3", "P4", "P5"];
/// The Hi-Z image's resource index in P2 to P5 (m8/read-0x1008993700.md).
pub const HIZ_RESOURCE: u32 = 4;
/// Flips to true only when a native writer of the Hi-Z pyramid is proven (U2 named and native).
pub const HIZ_PRODUCER_PROVEN: bool = false;

// ---------------------------------------------------------------------------------------------
// The content hash (ported from shaders.rs: hash_words, program_checked)
// ---------------------------------------------------------------------------------------------

/// The hash of program words (the old core's `hash_words`: std's default hasher over the slice).
pub fn content_hash(words: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}

/// How many leading words of `code` the program covers: up to its last decoded instruction.
pub fn program_extent(code: &[u32]) -> Result<usize, &'static str> {
    let insts = rdna::decode_program(code).map_err(|_| refusal::PGM_UNDECODABLE)?;
    let last = insts.last().ok_or(refusal::PGM_EMPTY)?;
    let words = (last.pc / 4 + last.len as u32) as usize;
    Ok(words.min(code.len()))
}

/// The program address the compute registers name: COMPUTE_PGM_LO << 8 | (HI & 0xFF) << 40.
pub fn program_address(regs: &Regs) -> u64 {
    let lo = regs.get(Space::Sh, REG_PGM_LO) as u64;
    let hi = regs.get(Space::Sh, REG_PGM_LO + 1) as u64;
    (lo << 8) | ((hi & 0xFF) << 40)
}

// ---------------------------------------------------------------------------------------------
// The registry of the game's shader objects
// ---------------------------------------------------------------------------------------------

/// What the registry knows of one program address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// Registered: the registration number and the code size in bytes.
    Registered { number: u64, size: usize },
    Absent,
    /// The entry changed while it was read.
    Moving,
}

pub trait ProgramRegistry: Send + Sync {
    /// Changes whenever any shader object is registered (a cheap read).
    fn epoch(&self) -> u64;
    fn lookup(&self, addr: u64) -> Lookup;
}

/// The Agc shader-object registry of the HLE port: the game's own `sceAgcCreateShader` calls.
pub struct AgcRegistry;

impl ProgramRegistry for AgcRegistry {
    fn epoch(&self) -> u64 {
        crate::hle::libs::agc::shader_registrations()
    }

    fn lookup(&self, addr: u64) -> Lookup {
        use crate::hle::libs::agc;
        for _ in 0..2 {
            let Some(number) = agc::shader_registration(addr) else { return Lookup::Absent };
            let Some(size) = agc::shader_code_size(addr) else { return Lookup::Absent };
            if agc::shader_registration(addr) == Some(number) {
                return Lookup::Registered { number, size };
            }
        }
        Lookup::Moving
    }
}

// ---------------------------------------------------------------------------------------------
// Counts
// ---------------------------------------------------------------------------------------------

/// Dispatch counts by program (cumulative once published), and what the consumer did with them.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct CsCounts {
    /// Registered content hash -> (direct, indirect).
    pub programs: HashMap<u64, (u64, u64)>,
    /// Dispatches whose program could not be identified, by refusal name -> (direct, indirect).
    pub unhashed: BTreeMap<&'static str, (u64, u64)>,
    /// Dispatches the consumer recorded.
    pub recorded: u64,
    /// Dispatches the consumer refused, by (name, detail).
    pub refused: BTreeMap<(&'static str, u32), u64>,
}

impl CsCounts {
    pub fn note(&mut self, id: Result<u64, &'static str>, indirect: bool) {
        let slot = match id {
            Ok(h) => self.programs.entry(h).or_insert((0, 0)),
            Err(n) => self.unhashed.entry(n).or_insert((0, 0)),
        };
        if indirect {
            slot.1 += 1;
        } else {
            slot.0 += 1;
        }
    }

    pub fn verdict(&mut self, v: Verdict) {
        match v {
            Verdict::Done => self.recorded += 1,
            Verdict::Skip(n) => *self.refused.entry((n, NO_DETAIL)).or_insert(0) += 1,
            Verdict::SkipDetail(n, d) => *self.refused.entry((n, d)).or_insert(0) += 1,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.programs.is_empty() && self.unhashed.is_empty()
    }

    pub fn add(&mut self, o: &CsCounts) {
        for (k, v) in &o.programs {
            let s = self.programs.entry(*k).or_insert((0, 0));
            s.0 += v.0;
            s.1 += v.1;
        }
        for (k, v) in &o.unhashed {
            let s = self.unhashed.entry(*k).or_insert((0, 0));
            s.0 += v.0;
            s.1 += v.1;
        }
        self.recorded += o.recorded;
        for (k, v) in &o.refused {
            *self.refused.entry(*k).or_insert(0) += *v;
        }
    }

    /// (direct, indirect) over everything counted.
    pub fn totals(&self) -> (u64, u64) {
        let all = self.programs.values().chain(self.unhashed.values());
        all.fold((0, 0), |a, v| (a.0 + v.0, a.1 + v.1))
    }

    /// (direct, indirect) of one program.
    pub fn of(&self, hash: u64) -> (u64, u64) {
        self.programs.get(&hash).copied().unwrap_or((0, 0))
    }

    /// The rows of the counts, CUMULATIVE since the readers started (all queues added):
    ///
    /// `NFRAME CS total decoded= direct= indirect= programs= unhashed= recorded= refused=`
    /// `NFRAME CS program=<16 hex> readback=<P1..P7 or -> direct= indirect=`: P1 to P7 first, always (zero
    /// when not seen), then `program=cs_pgm_unregistered` always, then any other unidentified-program name
    /// seen, then the other programs, most dispatches first.
    /// `NFRAME SKIP class=dispatch by=compute name=<name>[:<detail>] count=` per consumer refusal.
    ///
    /// Empty when no dispatch was counted.
    pub fn rows(&self) -> Vec<String> {
        if self.is_empty() {
            return Vec::new();
        }
        let (direct, indirect) = self.totals();
        let unhashed: u64 = self.unhashed.values().map(|v| v.0 + v.1).sum();
        let refused: u64 = self.refused.values().sum();
        let mut rows = vec![format!(
            "NFRAME CS total decoded={} direct={direct} indirect={indirect} programs={} unhashed={unhashed} recorded={} refused={refused}",
            direct + indirect,
            self.programs.len(),
            self.recorded
        )];
        for (mark, hash, _) in READBACK {
            let (d, i) = self.of(hash);
            rows.push(format!("NFRAME CS program={hash:016x} readback={mark} direct={d} indirect={i}"));
        }
        let un = self.unhashed.get(refusal::PGM_UNREGISTERED).copied().unwrap_or((0, 0));
        rows.push(format!("NFRAME CS program={} readback=- direct={} indirect={}", refusal::PGM_UNREGISTERED, un.0, un.1));
        for (n, v) in &self.unhashed {
            if *n != refusal::PGM_UNREGISTERED {
                rows.push(format!("NFRAME CS program={n} readback=- direct={} indirect={}", v.0, v.1));
            }
        }
        let mut others: Vec<(&u64, &(u64, u64))> = self.programs.iter().filter(|(h, _)| readback_mark(**h).is_none()).collect();
        others.sort_by_key(|(h, v)| (std::cmp::Reverse(v.0 + v.1), **h));
        for (h, v) in others {
            rows.push(format!("NFRAME CS program={h:016x} readback=- direct={} indirect={}", v.0, v.1));
        }
        for ((n, d), c) in &self.refused {
            let name = if *d == NO_DETAIL { n.to_string() } else { format!("{n}:{d:#x}") };
            rows.push(format!("NFRAME SKIP class=dispatch by=compute name={name} count={c}"));
        }
        rows
    }
}

// ---------------------------------------------------------------------------------------------
// The book one reader keeps
// ---------------------------------------------------------------------------------------------

/// What the reader hands a consumer for each dispatch (contracts section 1, `At`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub queue: u32,
    /// The queue's title submission number.
    pub submit: u64,
    /// The packet's guest address.
    pub packet: u64,
    /// The queue's packet number.
    pub seq: u64,
}

/// A range of guest memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRange {
    pub base: u64,
    pub len: u64,
}

/// A dispatch packet (contracts section 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchPacket {
    /// Direct dispatches: the groups (or threads, with USE_THREAD_DIMENSIONS) the packet names.
    pub groups: Option<[u32; 3]>,
    /// Indirect dispatches: the 12 bytes of arguments the game (or its GPU work) wrote. Never read by the reader.
    pub indirect: Option<GuestRange>,
    pub initiator: u32,
    /// The packet carries the predicate bit and a SET_PREDICATION is active.
    pub predicated: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Done,
    Skip(&'static str),
    /// A refusal with a detail (the unknown bits, a register).
    SkipDetail(&'static str, u32),
}

/// What the reader calls for each dispatch once its program is known (contracts section 1, `Consumer`,
/// narrowed to dispatches). On the reader's thread, inline.
pub trait DispatchSink: Send {
    /// `program`: the registered content hash. `regs`: the state after the packet's own writes.
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict;
}

struct Cached {
    number: u64,
    /// The registry epoch this entry was last checked at.
    checked: u64,
    id: Result<u64, &'static str>,
}

/// One reader's compute state: the program-hash cache, the counts since the last publish, and the
/// consumer (if one is installed).
pub struct ComputeBook {
    registry: Arc<dyn ProgramRegistry>,
    cache: HashMap<u64, Cached>,
    /// Counted since the last `take_pending` (the reader's window step publishes and clears it).
    pub pending: CsCounts,
    pub sink: Option<Box<dyn DispatchSink>>,
    /// Programs hashed (a cache miss: the words read and decoded).
    pub hashed: u64,
}

impl ComputeBook {
    pub fn new(registry: Arc<dyn ProgramRegistry>) -> ComputeBook {
        ComputeBook { registry, cache: HashMap::new(), pending: CsCounts::default(), sink: None, hashed: 0 }
    }

    /// The book of a native boot: the game's own shader registry.
    pub fn live() -> ComputeBook {
        Self::new(Arc::new(AgcRegistry))
    }

    pub fn take_pending(&mut self) -> CsCounts {
        std::mem::take(&mut self.pending)
    }

    /// The registered content hash of the program at `addr`, or the name of why it has none. Cost: one
    /// atomic read and one map lookup while no shader object is registered; the registry's lock and a
    /// comparison after one is; the program's words read and decoded once per registration.
    pub fn identify(&mut self, host: &dyn Host, addr: u64) -> Result<u64, &'static str> {
        let epoch = self.registry.epoch();
        if let Some(e) = self.cache.get(&addr) {
            if e.checked == epoch {
                return e.id;
            }
        }
        match self.registry.lookup(addr) {
            Lookup::Absent => {
                self.cache.remove(&addr);
                Err(refusal::PGM_UNREGISTERED)
            }
            Lookup::Moving => Err(refusal::PGM_REGISTRATION_MOVED),
            Lookup::Registered { number, size } => {
                if let Some(e) = self.cache.get_mut(&addr) {
                    if e.number == number {
                        e.checked = epoch;
                        return e.id;
                    }
                }
                let id = hash_program(host, addr, size);
                self.hashed += 1;
                // A read failure may pass (the mapping can change); a decode failure is the code's own.
                if !matches!(id, Err(refusal::PGM_UNREADABLE)) {
                    self.cache.insert(addr, Cached { number, checked: epoch, id });
                }
                id
            }
        }
    }

    /// Counts one dispatch under its program, and offers it to the consumer.
    pub fn dispatch(&mut self, host: &dyn Host, at: &At, packet: Result<DispatchPacket, &'static str>, addr: u64, regs: &Regs, indirect: bool) {
        let id = self.identify(host, addr);
        self.pending.note(id, indirect);
        if let Some(sink) = self.sink.as_mut() {
            let verdict = match (id, packet) {
                (Err(n), _) | (_, Err(n)) => Verdict::Skip(n),
                (Ok(h), Ok(d)) => sink.dispatch(at, &d, h, regs),
            };
            self.pending.verdict(verdict);
        }
    }
}

/// Reads the program's words through the host and hashes them as the old core does.
fn hash_program(host: &dyn Host, addr: u64, size: usize) -> Result<u64, &'static str> {
    let n = size / 4;
    if n == 0 || !host.mapped(addr, 4 * n as u64) {
        return Err(refusal::PGM_UNREADABLE);
    }
    let code: Vec<u32> = (0..n as u64).map(|i| host.rd32(addr + 4 * i)).collect();
    let words = program_extent(&code)?;
    Ok(content_hash(&code[..words]))
}

// ---------------------------------------------------------------------------------------------
// Part 2: the dispatch consumer, against the contracts
// ---------------------------------------------------------------------------------------------

/// Contracts section 2: a tick of a queue's timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tick(pub u64);

/// Contracts section 3: the writer generation of a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gen(pub u64);

/// Contracts section 3: whether a range's writers are known and done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Settle {
    Proven(Gen),
    Pending { q: u32, tick: Tick },
    Unknown(&'static str),
}

/// Contracts section 3, the part a dispatch uses (lane M implements the whole).
pub trait GuestMem: Send {
    fn read(&mut self, r: GuestRange, out: &mut [u8]) -> Result<Gen, &'static str>;
    fn settled(&self, r: GuestRange) -> Settle;
    /// A recorder declares a GPU write.
    fn gpu_write(&mut self, q: u32, tick: Tick, r: GuestRange);
}

/// Until lane M lands: nothing is readable and nothing is known.
pub struct NoGuestMem;

impl GuestMem for NoGuestMem {
    fn read(&mut self, _r: GuestRange, _out: &mut [u8]) -> Result<Gen, &'static str> {
        Err(refusal::BUFFER_UNRESOLVED)
    }

    fn settled(&self, _r: GuestRange) -> Settle {
        Settle::Unknown(refusal::CPU_WRITE_UNKNOWN)
    }

    fn gpu_write(&mut self, _q: u32, _tick: Tick, _r: GuestRange) {}
}

/// Contracts section 2, the part a dispatch uses (lane S implements the whole).
pub trait Completion: Send + Sync {
    /// The newest tick of queue `q` proven done; 0 = none.
    fn complete_through(&self, q: u32) -> u64;
}

/// Contracts section 5: a compute program's key. Until lanes M and D land, the spec is the wave size only
/// (DRAFT-S2-COMPUTE-STORE section 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeSpec {
    pub wave64: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ComputeId {
    pub cs: NonZeroU64,
    pub spec: ComputeSpec,
}

/// Contracts section 5.
#[derive(Clone, Copy, Debug)]
pub struct ComputeObject {
    pub shader: vk::ShaderEXT,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub push: bool,
    pub sgpr_pc: bool,
    pub local_size: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindKind {
    Buffer,
    Image,
    Sampler,
}

/// One resource of a stored program (DRAFT-S2-COMPUTE-STORE section 5: `bindings`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CsBinding {
    /// The program's resource index (as the translator's plan numbers them).
    pub res: u32,
    pub kind: BindKind,
    /// The program stores to it.
    pub writes: bool,
}

/// What the store holds for a program: the object plus what the dispatch must check and bind. The header
/// fields are the ones captured from the game's own shader object (not from a dispatch's registers).
#[derive(Clone, Debug)]
pub struct CsProgram {
    pub object: ComputeObject,
    pub bindings: Vec<CsBinding>,
    /// COMPUTE_PGM_RSRC2 of the header (its user-SGPR count is bits 1 to 5).
    pub rsrc2: u32,
}

/// Contracts section 5, `ShaderStore::compute`. Lookup only: nothing compiles in a frame.
pub trait ComputeStore: Send + Sync {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str>;
}

/// The native store has no compute form yet (lane F, after g181 merges): every lookup misses.
pub struct NoComputeStore;

impl ComputeStore for NoComputeStore {
    fn compute(&self, _id: &ComputeId) -> Result<CsProgram, &'static str> {
        Err(refusal::STORE_MISS)
    }
}

/// A resolved resource, ready to bind (handles are the device's; `range` is the guest range a buffer
/// stands for, so a write can be declared to the memory contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub res: u32,
    pub kind: BindKind,
    pub handle: u64,
    pub offset: u64,
    pub size: u64,
    pub range: Option<GuestRange>,
}

/// Turns a program's binding into a device resource: buffers through the memory contract (lane M), images
/// through the image store (lane D). Reads the descriptor from the registers and guest memory; refuses by name.
pub trait ResourceResolver: Send {
    fn resolve(&mut self, at: &At, regs: &Regs, program: &CsProgram, b: &CsBinding) -> Result<Resolved, &'static str>;
}

/// Until lanes M and D land: nothing resolves.
pub struct Unresolved;

impl ResourceResolver for Unresolved {
    fn resolve(&mut self, _at: &At, _regs: &Regs, _program: &CsProgram, b: &CsBinding) -> Result<Resolved, &'static str> {
        Err(match b.kind {
            BindKind::Buffer => refusal::BUFFER_UNRESOLVED,
            BindKind::Image => refusal::IMAGE_UNRESOLVED,
            BindKind::Sampler => refusal::SAMPLER_UNRESOLVED,
        })
    }
}

/// Everything the recorder is given for one dispatch.
pub struct Recording<'a> {
    pub at: &'a At,
    pub program: &'a CsProgram,
    pub id: ComputeId,
    /// The user-data dwords (COMPUTE_USER_DATA_0 up to the program's count).
    pub user_data: &'a [u32],
    pub bindings: &'a [Resolved],
    /// Thread groups to run (USE_THREAD_DIMENSIONS already converted).
    pub groups: [u32; 3],
    /// COMPUTE_START_X/Y/Z.
    pub start: [u32; 3],
}

/// Lane S's side: records the dispatch into the queue's command buffer and returns the tick the queue
/// reaches when it is done (`Completion::mark`). The contracts name no record call, so this seam is the
/// one place the consumer meets S; the merge decides its final shape.
pub trait DispatchRecorder: Send {
    fn record(&mut self, r: &Recording<'_>) -> Result<Tick, &'static str>;
}

/// The consumer: one per reader. Checks run in this order, the first failure refuses the dispatch:
/// predication, store lookup, initiator bits, NUM_THREAD against the header, RSRC2 against the header,
/// user-SGPR count, Hi-Z (P2 to P5), group counts (indirect arguments by the memory contract), the other
/// resources, then recording.
pub struct ComputeConsumer {
    pub store: Arc<dyn ComputeStore>,
    pub mem: Box<dyn GuestMem>,
    pub completion: Arc<dyn Completion>,
    pub resolver: Box<dyn ResourceResolver>,
    pub recorder: Box<dyn DispatchRecorder>,
}

impl ComputeConsumer {
    fn groups(&mut self, d: &DispatchPacket, local: [u32; 3]) -> Result<[u32; 3], Verdict> {
        let mut g = match (d.groups, d.indirect) {
            (Some(g), None) => g,
            (None, Some(r)) => {
                // Arguments the GPU wrote are read only when their writer is complete.
                match self.mem.settled(r) {
                    Settle::Proven(_) => {}
                    Settle::Pending { q, tick } => {
                        if self.completion.complete_through(q) < tick.0 {
                            return Err(Verdict::Skip(refusal::DESC_BLOCK_GPU_WRITTEN));
                        }
                    }
                    Settle::Unknown(n) => return Err(Verdict::Skip(n)),
                }
                let mut raw = [0u8; 12];
                self.mem.read(r, &mut raw).map_err(Verdict::Skip)?;
                let w = |i: usize| u32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]]);
                [w(0), w(1), w(2)]
            }
            // The reader builds exactly one of them.
            _ => return Err(Verdict::Skip(refusal::PACKET_SHORT)),
        };
        if d.initiator & INITIATOR_USE_THREAD_DIMENSIONS != 0 {
            // The sizes are threads: groups are their quotient, rounded up.
            for k in 0..3 {
                g[k] = g[k].div_ceil(local[k].max(1));
            }
        }
        Ok(g)
    }
}

impl DispatchSink for ComputeConsumer {
    fn dispatch(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Verdict {
        match self.run(at, d, program, regs) {
            Ok(()) => Verdict::Done,
            Err(v) => v,
        }
    }
}

impl ComputeConsumer {
    fn run(&mut self, at: &At, d: &DispatchPacket, program: u64, regs: &Regs) -> Result<(), Verdict> {
        if d.predicated {
            return Err(Verdict::Skip(refusal::PREDICATION_UNPROVEN));
        }
        let cs = NonZeroU64::new(program).ok_or(Verdict::Skip(refusal::PGM_EMPTY))?;
        let wave64 = d.initiator & INITIATOR_W32 == 0;
        let id = ComputeId { cs, spec: ComputeSpec { wave64 } };
        let prog = self.store.compute(&id).map_err(Verdict::Skip)?;
        let unknown = d.initiator & !INITIATOR_KNOWN;
        if unknown != 0 {
            return Err(Verdict::SkipDetail(refusal::INITIATOR_BITS_UNKNOWN, unknown));
        }
        // The dispatch must run the object as the game created it: the old core masks the high half of
        // NUM_THREAD and takes RSRC2 from the registers; native refuses what differs (counted, not guessed).
        let mut local = [0u32; 3];
        for (k, l) in local.iter_mut().enumerate() {
            let w = regs.get(Space::Sh, REG_NUM_THREAD_X + k as u32);
            if w >> 16 != 0 {
                return Err(Verdict::Skip(refusal::PARTIAL_GROUP));
            }
            *l = w & 0xFFFF;
        }
        if local != prog.object.local_size || regs.get(Space::Sh, REG_RSRC2) != prog.rsrc2 {
            return Err(Verdict::Skip(refusal::REGS_DIFFER_HEADER));
        }
        let user_sgprs = (prog.rsrc2 >> 1) & 0x1F;
        if user_sgprs > MAX_USER_SGPRS {
            return Err(Verdict::Skip(refusal::USER_SGPR_OVER_16));
        }
        // The Hi-Z pyramid has no native writer: P2 to P5 refuse before any argument or resource is read.
        if !HIZ_PRODUCER_PROVEN
            && readback_mark(program).is_some_and(|m| HIZ_PROGRAMS.contains(&m))
            && prog.bindings.iter().any(|b| b.res == HIZ_RESOURCE && b.kind == BindKind::Image)
        {
            return Err(Verdict::Skip(refusal::HIZ_SOURCE_UNPROVEN));
        }
        let groups = self.groups(d, local)?;
        let mut resolved = Vec::with_capacity(prog.bindings.len());
        for b in &prog.bindings {
            resolved.push(self.resolver.resolve(at, regs, &prog, b).map_err(Verdict::Skip)?);
        }
        if groups.contains(&0) {
            // Nothing to run (the old core counts a no-op too).
            return Ok(());
        }
        let user_data: Vec<u32> = (0..user_sgprs).map(|i| regs.get(Space::Sh, REG_USER_DATA + i)).collect();
        let start = [regs.get(Space::Sh, REG_START_X), regs.get(Space::Sh, REG_START_X + 1), regs.get(Space::Sh, REG_START_X + 2)];
        let tick = self
            .recorder
            .record(&Recording { at, program: &prog, id, user_data: &user_data, bindings: &resolved, groups, start })
            .map_err(Verdict::Skip)?;
        // What the program wrote, declared to the memory contract at the tick the queue reaches.
        for (b, r) in prog.bindings.iter().zip(&resolved) {
            if b.writes {
                if let Some(range) = r.range {
                    self.mem.gpu_write(at.queue, tick, range);
                }
            }
        }
        Ok(())
    }
}
