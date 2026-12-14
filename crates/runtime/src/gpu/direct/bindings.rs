//! Store and R-RES interfaces. All input values come from the native record.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed}};

use ash::vk;

use super::derive::{DerivedRun, Index, ProgramShape, card};
use super::part::Refusal;
use super::plan::{LoweredStage, PtrRef, SgprIface};
use super::record::{NotOwned, ROOT_SLOTS, RootSlot, StateRun, View};
use super::shaders::GraphicsShaders;
use crate::gpu::forward::{LocalCause, PacketWord};
use crate::mem::GuestCopyError;

pub const MAX_PUSH: usize = 64;
pub const INFO_DWORDS: usize = rdna::translate::RES_INFO_DWORDS as usize;

#[derive(Clone, Copy)]
pub struct ProgramPlan<'a> {
    pub vertex: StagePlan<'a>,
    pub pixel: Option<StagePlan<'a>>,
    pub empty_vertex_input: bool,
    pub reads_draw_index: bool,
}

#[derive(Clone, Copy)]
pub struct Program<'a> {
    pub shaders: GraphicsShaders,
    pub set_layout: vk::DescriptorSetLayout,
    pub pipeline_layout: vk::PipelineLayout,
    pub plan: ProgramPlan<'a>,
}

/// Implement against an immutable startup store. Lookup must never wait,
/// compile, allocate, or retain the caller's record.
pub trait ProgramSource {
    fn lookup(&self, key: ProgramShape) -> Option<Program<'_>>;

    /// A store that keeps saved recipes rather than a state-run plan (the startup store, `walk_live`)
    /// values one run's SGPR blocks and raw descriptor words into `out` itself. None: `lookup`'s plan
    /// is a state-run plan, lowered by `lower_stage`.
    fn saved_run(
        &self, _key: ProgramShape, _run: super::walk_live::SavedInput, _out: &mut super::walk_live::SavedRun,
    ) -> Option<Result<(), NotOwned>> {
        None
    }
}

#[derive(Clone, Copy)]
pub struct StagePlan<'a> {
    pub code_hash: u64,
    pub dwords: u16,
    /// A push stage: its byte offset in the two-dword push constant range, 0 for VS, 4 for FS. A
    /// uniform stage: its own range of the ring, no push constant.
    pub iface: SgprIface,
    /// Binding of the stage's SGPR block in the program's push set.
    pub sgpr_binding: u32,
    pub words: &'a [SgprWord],
    pub resources: &'a [ResourceRead],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SgprWord {
    pub dst: u16,
    pub src: Word,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Word {
    RootAddress { high: bool },
    StreamAddress { high: bool },
    SlotAddress { bit: u8, high: bool },
    Slot { bit: u8, byte: u32 },
    Stream { entry: u8, dword: u8 },
    // The saved recipe's own sources, valued by `evaluate_stage` from the sealed walk's record and
    // checked guest reads. The state-run path below has none of them: it refuses them.
    /// User data word k: the root pair or the start instance, from the record.
    User(u8),
    /// The dword `byte` bytes past the stage's pointer number `ptr`.
    Load { ptr: u16, byte: u32 },
    /// The program's code address (the sealed header's entry), low or high dword.
    CodeBase { high: bool },
    Const(u32),
    /// Low or high dword of the stage's pointer number `ptr` plus `bias`.
    PtrLo { ptr: u16, bias: u32 },
    PtrHi { ptr: u16, bias: u32 },
}

impl Word {
    /// A recipe source the state-run path cannot value.
    fn extended(self) -> bool {
        matches!(self, Self::User(_) | Self::Load { .. } | Self::CodeBase { .. } | Self::Const(_)
            | Self::PtrLo { .. } | Self::PtrHi { .. })
    }
}

#[derive(Clone, Copy)]
pub enum ResourceLocation {
    Slot { bit: u8, byte: u32 },
    Stream { entry: u8 },
}

#[derive(Clone, Copy)]
pub enum ResourceKind {
    Buffer,
    Image,
    Sampler { compare: bool },
}

#[derive(Clone, Copy)]
pub struct ResourceRead {
    pub kind: ResourceKind,
    pub location: ResourceLocation,
    pub binding: u32,
    pub info_dst: Option<u16>,
    /// None when the capture predates resource write metadata.
    pub written: Option<bool>,
    /// Some(false) is Buffer, Some(true) is Global.
    pub global: Option<bool>,
}

/// Class P facts in translation-plan order, before mapping to descriptor slots.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceWriteBits {
    pub written: bool,
    /// None for resources other than Buffer and Global.
    pub global: Option<bool>,
}

#[derive(Clone, Copy)]
pub struct StageResourceFacts<'a> {
    pub code_hash: u64,
    /// None means this stage has no captured metadata, even if it binds resources.
    pub write_bits: Option<&'a [ResourceWriteBits]>,
}

#[derive(Clone, Copy)]
pub struct Resolved<T> {
    pub descriptor: T,
    /// Translator resource info, derived from the accepted resource binding.
    pub info: [u32; INFO_DWORDS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedView {
    pub handle: vk::ImageView,
    pub layout: vk::ImageLayout,
}

/// This is CPU work once per state run, a stage 1 limit like the indirect
/// copy. Translated shaders consume SgprData and individual descriptors and
/// do not walk the game's tables on the card.
///
/// Return only GPU-ready, already retained handles. A miss must return
/// promptly. On a recording thread these methods cannot wait, lock, or allocate.
pub trait ResourceResolver {
    fn buffer(&self, _vsharp: [u32; 4]) -> Option<Resolved<vk::DescriptorBufferInfo>> {
        None
    }
    fn image(&self, _tsharp: [u32; 8]) -> Option<Resolved<ResolvedView>> {
        None
    }
    fn sampler(&self, _ssharp: [u32; 4], _compare: bool) -> Option<Resolved<vk::Sampler>> {
        None
    }
    fn index(&self, _range: Index) -> Option<vk::DescriptorBufferInfo> {
        None
    }
    fn attachment(&self, _view: View) -> Option<ResolvedView> {
        None
    }
}

/// How an SGPR descriptor binds the ring: a storage block is the whole ring (the stage reads from a
/// pushed base); a uniform block is its own range, `offset` bytes past the part's block base.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_pass) struct SgprBlock {
    pub uniform: bool,
    /// Bytes from the part's block base (uniform only).
    pub offset: u32,
    /// Bytes of the block rounded up to 16 (uniform only).
    pub range: u32,
}

impl SgprBlock {
    pub const STORAGE: Self = Self { uniform: false, offset: 0, range: 0 };
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum Descriptor {
    Sgpr(u32, SgprBlock),
    Buffer(u32, vk::DescriptorBufferInfo),
    Image(u32, ResolvedView),
    Sampler(u32, vk::Sampler),
}

impl Descriptor {
    pub fn binding(self) -> u32 {
        match self {
            Self::Sgpr(i, _) | Self::Buffer(i, _) | Self::Image(i, _) | Self::Sampler(i, _) => i,
        }
    }
}

#[derive(Clone)]
pub(in crate::gpu::native_pass) struct Descriptors {
    words: [Descriptor; MAX_PUSH],
    len: usize,
}

impl Descriptors {
    pub fn new() -> Self {
        Self {
            words: [Descriptor::Sgpr(0, SgprBlock::STORAGE); MAX_PUSH],
            len: 0,
        }
    }

    pub fn items(&self) -> &[Descriptor] {
        &self.words[..self.len]
    }

    pub(in crate::gpu::native_pass) fn push(&mut self, desc: Descriptor, limit: usize) -> Result<(), NotOwned> {
        if self.len >= limit.min(MAX_PUSH) {
            return Err(NotOwned::reason("push_descriptor_capacity"));
        }
        if self.items().iter().any(|d| d.binding() == desc.binding()) {
            return Err(NotOwned::reason("program_descriptor_alias"));
        }
        self.words[self.len] = desc;
        self.len += 1;
        Ok(())
    }
}

const SLOT_FIELDS: [&str; ROOT_SLOTS.len()] = [
    "slot.constants",
    "slot.material",
    "slot.mesh",
    "slot.resources",
    "slot.instances",
];

fn slot<'a>(run: &StateRun<'a>, bit: u8) -> Result<RootSlot<'a>, NotOwned> {
    let i = ROOT_SLOTS
        .iter()
        .position(|&b| b == bit)
        .ok_or(NotOwned::reason("program_root_slot"))?;
    card(run.slots[i], SLOT_FIELDS[i])
}

fn slot_words<const N: usize>(input: &StateRun<'_>, bit: u8, byte: u32) -> Result<[u32; N], NotOwned> {
    let bytes = slot(input, bit)?.bytes;
    let at = byte as usize;
    let bytes = bytes.get(at..at + N * 4).ok_or(NotOwned::reason("root_slot_bounds"))?;
    Ok(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap())
    }))
}

fn lower_word(input: &StateRun<'_>, run: DerivedRun, word: Word) -> Result<u32, NotOwned> {
    if word.extended() { return Err(NotOwned::reason("program_interface")); }
    let stream = run.stream.expect("derived stream");
    let address_word = |addr, high| if high { (addr >> 32) as u32 } else { addr as u32 };
    Ok(match word {
        Word::RootAddress { high } => address_word(run.root, high),
        Word::StreamAddress { high } => address_word(stream.pointer, high),
        Word::SlotAddress { bit, high } => address_word(slot(input, bit)?.address, high),
        Word::Slot { bit, byte } => slot_words::<1>(input, bit, byte)?[0],
        Word::Stream { entry, dword } => stream
            .vsharp
            .get(usize::from(entry))
            .and_then(|v| v.get(usize::from(dword)))
            .copied()
            .ok_or(NotOwned::reason("program_vertex_stream"))?,
        Word::User(_) | Word::Load { .. } | Word::CodeBase { .. } | Word::Const(_)
        | Word::PtrLo { .. } | Word::PtrHi { .. } => return Err(NotOwned::reason("program_interface")),
    })
}

fn resource_words<const N: usize>(
    input: &StateRun<'_>,
    run: DerivedRun,
    location: ResourceLocation,
) -> Result<[u32; N], NotOwned> {
    match location {
        ResourceLocation::Slot { bit, byte } => slot_words(input, bit, byte),
        ResourceLocation::Stream { entry } => run
            .stream
            .expect("derived stream")
            .vsharp
            .get(usize::from(entry))
            .and_then(|v| v.as_slice().try_into().ok())
            .ok_or(NotOwned::reason("program_vertex_stream")),
    }
}

pub(super) fn lower_stage(
    input: &StateRun<'_>,
    run: DerivedRun,
    stage: StagePlan<'_>,
    resolver: &impl ResourceResolver,
    words: &mut [u32],
    block: SgprBlock,
    descs: &mut Descriptors,
    limit: usize,
) -> Result<(), NotOwned> {
    descs.push(Descriptor::Sgpr(stage.sgpr_binding, block), limit)?;
    for &SgprWord { src, dst } in stage.words {
        *words
            .get_mut(usize::from(dst))
            .ok_or(NotOwned::reason("program_sgpr_layout"))? = lower_word(input, run, src)?;
    }
    for &resource in stage.resources {
        let binding = resource.binding;
        let (descriptor, info) = match resource.kind {
            ResourceKind::Buffer => {
                let resolved = resolver
                    .buffer(resource_words(input, run, resource.location)?)
                    .filter(|r| r.descriptor.buffer != vk::Buffer::null() && r.descriptor.range != 0)
                    .ok_or(NotOwned::reason("resolver_buffer"))?;
                (Descriptor::Buffer(binding, resolved.descriptor), resolved.info)
            }
            ResourceKind::Image => {
                let resolved = resolver
                    .image(resource_words(input, run, resource.location)?)
                    .filter(|r| r.descriptor.handle != vk::ImageView::null())
                    .ok_or(NotOwned::reason("resolver_image"))?;
                (Descriptor::Image(binding, resolved.descriptor), resolved.info)
            }
            ResourceKind::Sampler { compare } => {
                let resolved = resolver
                    .sampler(resource_words(input, run, resource.location)?, compare)
                    .filter(|r| r.descriptor != vk::Sampler::null())
                    .ok_or(NotOwned::reason("resolver_sampler"))?;
                (Descriptor::Sampler(binding, resolved.descriptor), resolved.info)
            }
        };
        descs.push(descriptor, limit)?;
        if let Some(dst) = resource.info_dst {
            let at = usize::from(dst);
            words
                .get_mut(at..at + INFO_DWORDS)
                .ok_or(NotOwned::reason("program_sgpr_layout"))?
                .copy_from_slice(&info);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The sealed-record evaluator (P3a). Every dword of a stage's SGPR block and descriptors comes from
// the walk's own record (the root words, the code base from the header's entry, the user count from
// its declared range, the start instance from the draw words) or from a checked guest read. No
// register of the old core supplies a value: its live registers are a refusal-only witness, compared
// by `store_client`, that has no way to return one.

/// Pointers one stage's evaluation keeps (the recipe's chain), and guest reads it makes.
pub const MAX_PTRS: usize = 64;
pub const MAX_READS: usize = 64;
/// Dwords one guest copy covers: the widest scalar load.
const MAX_GROUP: usize = 16;
/// Forwarded words (the old core's CPU copy of a GPU copy kernel) may be used only after the C1 row
/// for these words passes (99% compared, 0 different). Until a commit that cites it flips this, a
/// covered word refuses `bind_overlay`.
pub const WORDS_FORWARD_APPROVED: bool = false;

/// `next` is the dword after `prev` in the same pointer's memory.
fn adjacent(prev: Word, next: Word) -> bool {
    matches!((prev, next), (Word::Load { ptr: a, byte: x }, Word::Load { ptr: b, byte: y })
        if a == b && x.checked_add(4) == Some(y))
}

/// Loads from consecutive block dwords that read consecutive memory share one copy.
fn sgpr_group(words: &[SgprWord], at: usize) -> usize {
    let mut n = 1;
    while n < MAX_GROUP && at + n < words.len()
        && words[at + n - 1].dst.checked_add(1) == Some(words[at + n].dst)
        && adjacent(words[at + n - 1].src, words[at + n].src)
    {
        n += 1;
    }
    n
}

fn descriptor_group(words: &[Word], at: usize) -> usize {
    let mut n = 1;
    while n < MAX_GROUP && at + n < words.len() && adjacent(words[at + n - 1], words[at + n]) {
        n += 1;
    }
    n
}

/// Guest reads one evaluation of a stage makes: each memory pointer and each group of loads.
pub(super) fn read_count<'a>(
    pointers: &[PtrRef], words: &[SgprWord], descriptors: impl Iterator<Item = &'a [Word]>,
) -> usize {
    let mut reads = pointers.iter().filter(|ptr| matches!(ptr, PtrRef::Mem(..))).count();
    let mut at = 0;
    while at < words.len() {
        if matches!(words[at].src, Word::Load { .. }) {
            reads += 1;
            at += sgpr_group(words, at);
        } else {
            at += 1;
        }
    }
    for list in descriptors {
        let mut at = 0;
        while at < list.len() {
            if matches!(list[at], Word::Load { .. }) {
                reads += 1;
                at += descriptor_group(list, at);
            } else {
                at += 1;
            }
        }
    }
    reads
}

/// The guest's memory as the evaluator reads it. A failed read is a refusal, never a value.
pub trait GuestWords {
    /// A checked copy of the guest's bytes (`mem::copy_checked_walk_current` in game: the old core's armed bit is ignored, a held page is refused).
    fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError>;
    /// What the forward layer says about the dword at `address` whose guest value is `guest`.
    /// `Unknown` when forwarding cannot serve on this thread.
    fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord;
    /// `forwarded`, with the cause of an `Unknown` that came from the thread's local copy, when the
    /// answer can name one (a measuring tool's; the default names none).
    fn forwarded_cause(&mut self, address: u64, guest: u32) -> (PacketWord, Option<LocalCause>) {
        (self.forwarded(address, guest), None)
    }
}

/// The game's memory and the forward layer's read-only view, for one part open: one mapping
/// generation, taken before the first read.
pub struct Guest {
    generation: u64,
}

impl Guest {
    pub fn new() -> Self {
        Self { generation: crate::mem::MAP_GEN.load(Acquire) }
    }

    /// The same, under a generation taken earlier (the witness reads under its fill's).
    pub fn at(generation: u64) -> Self {
        Self { generation }
    }
}

impl GuestWords for Guest {
    fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
        crate::mem::copy_checked_walk_current(address, out, self.generation)
    }

    fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord {
        crate::gpu::forward::packet_word_current(address, guest)
    }

    fn forwarded_cause(&mut self, address: u64, guest: u32) -> (PacketWord, Option<LocalCause>) {
        crate::gpu::forward::packet_word_current_cause(address, guest)
    }
}

/// What a part open read, for the settled check: each range and the bytes the first read saw.
#[derive(Default)]
pub struct ReadLog {
    ranges: Vec<(u64, u32, u32)>,
    data: Vec<u8>,
}

impl ReadLog {
    pub fn clear(&mut self) {
        self.ranges.clear();
        self.data.clear();
    }

    fn push(&mut self, address: u64, bytes: &[u8]) {
        self.ranges.push((address, bytes.len() as u32, self.data.len() as u32));
        self.data.extend_from_slice(bytes);
    }

    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn ranges(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.ranges.iter().map(|&(address, len, at)| (address, &self.data[at as usize..(at + len) as usize]))
    }
}

/// The user data words the sealed record can give a stage.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct UserWords {
    /// The stage's declared user data dword count.
    pub count: u8,
    /// The first word of the root pair, and the pair, from the sealed root.
    pub root: Option<(u8, [u32; 2])>,
    /// The word the header names for the start instance, and the opener's start instance.
    pub instance: Option<(u8, u32)>,
}

impl UserWords {
    fn get(&self, k: u8) -> Option<u32> {
        if k >= self.count { return None; }
        if let Some((at, value)) = self.instance {
            if at == k { return Some(value); }
        }
        let (first, pair) = self.root?;
        match k.checked_sub(first) {
            Some(0) => Some(pair[0]),
            Some(1) => Some(pair[1]),
            _ => None,
        }
    }
}

/// Counters of one part open. Added to the totals at its end: nothing is counted when no part opens.
macro_rules! tally {
    ($($name:ident),+ $(,)?) => {
        #[derive(Default)]
        pub struct Tally {
            $(pub $name: u64,)+
            /// Guest reads of the part, the largest value is kept.
            pub reads_max: u64,
            /// The cause the settled source gave when it refused this part (`order_gate`).
            pub gate_cause: Option<&'static str>,
            pub open: Hist,
            pub read: Hist,
            pub by_refusal: ByRefusal,
        }

        struct Totals {
            $($name: AtomicU64,)+
            reads_max: AtomicU64,
            open: HistTotals,
            read: HistTotals,
            by_refusal: [AtomicU64; REFUSALS],
        }

        static TOTALS: Totals = Totals {
            $($name: AtomicU64::new(0),)+
            reads_max: AtomicU64::new(0),
            open: HistTotals::new(),
            read: HistTotals::new(),
            by_refusal: [const { AtomicU64::new(0) }; REFUSALS],
        };

        impl Tally {
            /// One Relaxed add for each nonzero counter.
            pub fn flush(&self) {
                $(if self.$name != 0 { TOTALS.$name.fetch_add(self.$name, Relaxed); })+
                TOTALS.reads_max.fetch_max(self.reads_max, Relaxed);
                // One uncontended lock, and only for a part the settled source refused.
                if let Some(cause) = self.gate_cause { *LAST_GATE_CAUSE.lock() = Some(cause); }
                TOTALS.open.add(&self.open);
                TOTALS.read.add(&self.read);
                for (total, &count) in TOTALS.by_refusal.iter().zip(&self.by_refusal.0) {
                    if count != 0 { total.fetch_add(count, Relaxed); }
                }
            }
        }

        fn totals() -> [(&'static str, u64); [$(stringify!($name)),+].len()] {
            [$((stringify!($name), TOTALS.$name.load(Relaxed))),+]
        }
    };
}

tally!(
    parts, runs, record_words, slot_reads, guest_reads, read_bytes, settle_calls, settle_ranges,
    forwarded, overlay_unknown, witness_reads, witness_refused, later_runs_refused, user_unsourced,
    instance_varies, held_pages, order_moved, order_reread, order_gate, refused,
);

/// The cause of the last part the settled source refused, for the `order_gate_cause=` field of the row.
static LAST_GATE_CAUSE: parking_lot::Mutex<Option<&'static str>> = parking_lot::Mutex::new(None);

const REFUSALS: usize = Refusal::ALL.len();
const BUCKETS: usize = 40;

pub struct ByRefusal([u64; REFUSALS]);

impl Default for ByRefusal {
    fn default() -> Self {
        Self([0; REFUSALS])
    }
}

/// Counts of ticks by power of two, and the largest.
#[derive(Clone, Copy)]
pub struct Hist {
    buckets: [u64; BUCKETS],
    max: u64,
}

impl Default for Hist {
    fn default() -> Self {
        Self { buckets: [0; BUCKETS], max: 0 }
    }
}

impl Hist {
    pub fn add(&mut self, ticks: u64) {
        self.buckets[((u64::BITS - ticks.leading_zeros()) as usize).min(BUCKETS - 1)] += 1;
        self.max = self.max.max(ticks);
    }
}

struct HistTotals {
    buckets: [AtomicU64; BUCKETS],
    max: AtomicU64,
}

impl HistTotals {
    const fn new() -> Self {
        Self { buckets: [const { AtomicU64::new(0) }; BUCKETS], max: AtomicU64::new(0) }
    }

    fn add(&self, hist: &Hist) {
        for (total, &count) in self.buckets.iter().zip(&hist.buckets) {
            if count != 0 { total.fetch_add(count, Relaxed); }
        }
        self.max.fetch_max(hist.max, Relaxed);
    }

    /// The upper bound, in ticks, of the bucket that holds the median, and the largest value.
    fn median_max(&self) -> (u64, u64) {
        let counts: [u64; BUCKETS] = std::array::from_fn(|i| self.buckets[i].load(Relaxed));
        let total: u64 = counts.iter().sum();
        let mut seen = 0;
        let median = counts.iter().position(|&count| { seen += count; seen * 2 >= total && total != 0 })
            .map_or(0, |bucket| if bucket == 0 { 0 } else { (1u64 << bucket) - 1 });
        (median, self.max.load(Relaxed))
    }
}

impl Tally {
    /// Counts the refusal an open ended with.
    pub fn refusal(&mut self, reason: Refusal) {
        self.refused += 1;
        self.by_refusal.0[reason as usize] += 1;
    }
}

/// The `NPASS C2_WORDS` row: the totals of every part open. All zero when none opened (the store
/// unset, or the pass unarmed).
pub(in crate::gpu::native_pass) fn render(out: &mut String, label: &str, armed: bool) {
    let by = |reason: Refusal| TOTALS.by_refusal[reason as usize].load(Relaxed);
    let named = [Refusal::BindRead, Refusal::BindUnknown, Refusal::BindOverlay, Refusal::Root, Refusal::ProgramInterface,
        Refusal::ForeignShader, Refusal::ShActionDiffers, Refusal::HeaderChanged];
    let other = TOTALS.by_refusal.iter().map(|count| count.load(Relaxed)).sum::<u64>()
        - named.iter().map(|&reason| by(reason)).sum::<u64>();
    let ns = |ticks: u64| (ticks as f64 * 1e9 / crate::gpu::flightrec::frequency_hz() as f64) as u64;
    let _ = write!(out, "NPASS C2_WORDS label={label} armed={}", u8::from(armed));
    for (name, value) in totals() {
        let _ = write!(out, " {name}={value}");
    }
    let source = if armed && crate::gpu::tune::c2w_emit() {
        crate::gpu::native_pass::rres_settle::RRES_SETTLE_SOURCE
    } else {
        super::store_client::SETTLE_SOURCE
    };
    let _ = write!(out, " settle_source={source}");
    let _ = write!(out, " order_gate_cause={}", LAST_GATE_CAUSE.lock().unwrap_or("-"));
    let _ = write!(out, " reads_per_part_max={}", TOTALS.reads_max.load(Relaxed));
    for (name, hist) in [("open", &TOTALS.open), ("read", &TOTALS.read)] {
        let (median, max) = hist.median_max();
        let _ = write!(out, " {name}_ns_p50={} {name}_ns_max={}", ns(median), ns(max));
    }
    for reason in named {
        let _ = write!(out, " {}={}", reason.name(), by(reason));
    }
    let _ = writeln!(out, " refused_other={other}");
}

/// The refusal of a failed copy: nothing is ever read as a default. A table or fault miss and a
/// held page are `bind_read`; a mapping that moved is `bind_unknown`.
pub fn copy_refusal(tally: &mut Tally, error: GuestCopyError) -> Refusal {
    match error {
        GuestCopyError::Table | GuestCopyError::Fault => Refusal::BindRead,
        GuestCopyError::Armed => {
            tally.held_pages += 1;
            Refusal::BindRead
        }
        GuestCopyError::Generation => Refusal::BindUnknown,
    }
}

/// One guest read context of a part open.
pub struct Cx<'a> {
    pub mem: &'a mut dyn GuestWords,
    pub log: &'a mut ReadLog,
    pub tally: &'a mut Tally,
}

impl Cx<'_> {
    /// A checked copy, kept in the read log. `slot` reads (the root slot table) are counted apart.
    pub fn copy(&mut self, address: u64, out: &mut [u8], slot: bool) -> Result<(), Refusal> {
        let start = crate::gpu::flightrec::now();
        let result = self.mem.copy(address, out);
        if slot {
            self.tally.slot_reads += 1;
        } else {
            self.tally.guest_reads += 1;
            self.tally.read_bytes += out.len() as u64;
            self.tally.read.add(crate::gpu::flightrec::now().saturating_sub(start));
        }
        result.map_err(|error| copy_refusal(self.tally, error))?;
        self.log.push(address, out);
        Ok(())
    }

    /// Consecutive dwords. Each is taken as the forward layer allows: a covered word, or one the
    /// forward layer cannot answer for on this thread, refuses `bind_overlay`.
    fn dwords(&mut self, address: u64, out: &mut [u32]) -> Result<(), Refusal> {
        let mut bytes = [0u8; MAX_GROUP * 4];
        let bytes = bytes.get_mut(..out.len() * 4).ok_or(Refusal::ProgramInterface)?;
        if address % 4 != 0 { return Err(Refusal::BindRead); }
        self.copy(address, bytes, false)?;
        for (i, (dword, chunk)) in out.iter_mut().zip(bytes.chunks_exact(4)).enumerate() {
            let guest = u32::from_le_bytes(chunk.try_into().unwrap());
            *dword = match self.mem.forwarded(address + 4 * i as u64, guest) {
                PacketWord::Uncovered => guest,
                PacketWord::Covered(word) => {
                    self.tally.forwarded += 1;
                    if !WORDS_FORWARD_APPROVED { return Err(Refusal::BindOverlay); }
                    word
                }
                PacketWord::Unknown => {
                    self.tally.overlay_unknown += 1;
                    return Err(Refusal::BindOverlay);
                }
            };
        }
        Ok(())
    }
}

/// The values of a part: the SGPR block and descriptor words of each run's stages.
#[derive(Default)]
pub struct Values {
    data: Vec<u32>,
    stages: Vec<StageOut>,
    resources: Vec<ResourceOut>,
}

#[derive(Clone, Copy)]
struct StageOut {
    run: u16,
    pixel: bool,
    at: u32,
    len: u32,
    first: u32,
    count: u32,
}

#[derive(Clone, Copy)]
struct ResourceOut {
    resource: u16,
    at: u32,
    len: u8,
}

/// What a part open evaluated, and what it read. Kept across parts: no allocation after warm-up.
#[derive(Default)]
pub struct PartWords {
    pub values: Values,
    pub reads: ReadLog,
}

impl PartWords {
    pub fn clear(&mut self) {
        self.values.data.clear();
        self.values.stages.clear();
        self.values.resources.clear();
        self.reads.clear();
    }

    fn stage(&self, run: usize, pixel: bool) -> Option<StageOut> {
        self.values.stages.iter().copied().find(|stage| usize::from(stage.run) == run && stage.pixel == pixel)
    }

    /// The SGPR block of a run's stage. The resolver's `Info` words are zero in it.
    pub fn sgpr(&self, run: usize, pixel: bool) -> Option<&[u32]> {
        let stage = self.stage(run, pixel)?;
        self.values.data.get(stage.at as usize..(stage.at + stage.len) as usize)
    }

    /// The `index`th Binding's descriptor words of a run's stage, with the recipe's resource index.
    pub fn descriptor(&self, run: usize, pixel: bool, index: usize) -> Option<(u16, &[u32])> {
        let stage = self.stage(run, pixel)?;
        let index = u32::try_from(index).ok().filter(|&index| index < stage.count)?;
        let out = *self.values.resources.get((stage.first + index) as usize)?;
        let words = self.values.data.get(out.at as usize..out.at as usize + usize::from(out.len))?;
        Some((out.resource, words))
    }

    pub fn stage_count(&self) -> usize {
        self.values.stages.len()
    }
}

/// What a stage's evaluation takes: the lowered stage, the sealed header's entry (the code base)
/// and the user words the record gives.
pub struct StageEval<'a> {
    pub stage: &'a LoweredStage,
    pub entry: u64,
    pub user: UserWords,
}

struct Eval<'a, 'c> {
    cx: &'a mut Cx<'c>,
    pointers: &'a [PtrRef],
    values: [Option<u64>; MAX_PTRS],
    user: UserWords,
    entry: u64,
}

impl Eval<'_, '_> {
    fn user_word(&mut self, k: u8) -> Result<u32, Refusal> {
        match self.user.get(k) {
            Some(value) => {
                self.cx.tally.record_words += 1;
                Ok(value)
            }
            None => {
                self.cx.tally.user_unsourced += 1;
                Err(Refusal::ProgramInterface)
            }
        }
    }

    /// A pointer of the chain, read once for the stage.
    fn pointer(&mut self, ordinal: u16) -> Result<u64, Refusal> {
        let at = usize::from(ordinal);
        let ptr = *self.pointers.get(at).ok_or(Refusal::ProgramInterface)?;
        if let Some(value) = self.values.get(at).ok_or(Refusal::ProgramInterface)?.as_ref() { return Ok(*value); }
        let value = match ptr {
            PtrRef::UserPtr(k) => {
                let high = k.checked_add(1).ok_or(Refusal::ProgramInterface)?;
                u64::from(self.user_word(k)?) | u64::from(self.user_word(high)?) << 32
            }
            PtrRef::Pc(offset) => self.entry.checked_add(offset).ok_or(Refusal::BindRead)?,
            PtrRef::Mem(parent, byte) => {
                let base = self.pointer(u16::try_from(parent).map_err(|_| Refusal::ProgramInterface)?)?;
                let address = base.checked_add(u64::from(byte)).ok_or(Refusal::BindRead)?;
                let mut pair = [0u32; 2];
                self.cx.dwords(address, &mut pair)?;
                u64::from(pair[0]) | u64::from(pair[1]) << 32
            }
        };
        self.values[at] = Some(value);
        Ok(value)
    }

    fn load(&mut self, ptr: u16, byte: u32, out: &mut [u32]) -> Result<(), Refusal> {
        let address = self.pointer(ptr)?.checked_add(u64::from(byte)).ok_or(Refusal::BindRead)?;
        self.cx.dwords(address, out)
    }

    /// A word that is not a load.
    fn word(&mut self, word: Word) -> Result<u32, Refusal> {
        Ok(match word {
            Word::User(k) => self.user_word(k)?,
            Word::CodeBase { high } => {
                self.cx.tally.record_words += 1;
                if high { (self.entry >> 32) as u32 } else { self.entry as u32 }
            }
            Word::Const(value) => value,
            Word::PtrLo { ptr, bias } => self.pointer(ptr)?.checked_add(u64::from(bias)).ok_or(Refusal::BindRead)? as u32,
            Word::PtrHi { ptr, bias } => (self.pointer(ptr)?.checked_add(u64::from(bias)).ok_or(Refusal::BindRead)? >> 32) as u32,
            // A load is read in a group; the state-run sources are not the recipe's.
            _ => return Err(Refusal::ProgramInterface),
        })
    }
}

/// Values a stage's SGPR block and descriptor words into `values`. On a refusal nothing of the stage
/// is valid: the caller clears the part.
pub fn evaluate_stage(
    cx: &mut Cx<'_>, input: StageEval<'_>, values: &mut Values, run: u16, pixel: bool,
) -> Result<(), Refusal> {
    let StageEval { stage, entry, user } = input;
    if stage.pointers.len() > MAX_PTRS { return Err(Refusal::ProgramInterface); }
    let words = &*stage.sgpr_words;
    let dwords = usize::from(stage.dwords);
    let mut eval = Eval { cx, pointers: &stage.pointers, values: [None; MAX_PTRS], user, entry };
    let at = values.data.len();
    values.data.resize(at + dwords, 0);
    let mut i = 0;
    while i < words.len() {
        let SgprWord { dst, src } = words[i];
        let dst = usize::from(dst);
        if dst >= dwords { return Err(Refusal::ProgramInterface); }
        if let Word::Load { ptr, byte } = src {
            let n = sgpr_group(words, i);
            if dst + n > dwords { return Err(Refusal::ProgramInterface); }
            let mut loaded = [0u32; MAX_GROUP];
            eval.load(ptr, byte, &mut loaded[..n])?;
            values.data[at + dst..at + dst + n].copy_from_slice(&loaded[..n]);
            i += n;
        } else {
            values.data[at + dst] = eval.word(src)?;
            i += 1;
        }
    }
    let first = values.resources.len();
    for resource in &*stage.resources {
        let list = &*resource.descriptor;
        let start = values.data.len();
        values.data.resize(start + list.len(), 0);
        let mut i = 0;
        while i < list.len() {
            if let Word::Load { ptr, byte } = list[i] {
                let n = descriptor_group(list, i);
                let mut loaded = [0u32; MAX_GROUP];
                eval.load(ptr, byte, &mut loaded[..n])?;
                values.data[start + i..start + i + n].copy_from_slice(&loaded[..n]);
                i += n;
            } else {
                values.data[start + i] = eval.word(list[i])?;
                i += 1;
            }
        }
        values.resources.push(ResourceOut {
            resource: resource.resource, at: start as u32, len: u8::try_from(list.len()).map_err(|_| Refusal::ProgramInterface)?,
        });
    }
    values.stages.push(StageOut {
        run, pixel, at: at as u32, len: dwords as u32, first: first as u32, count: (values.resources.len() - first) as u32,
    });
    Ok(())
}

#[cfg(test)]
pub(in crate::gpu::native_pass::direct) mod tests {
    use super::*;
    use super::super::plan::{self, Src, family, lower_stage};
    use super::super::record_tests::Fixture;
    use super::super::store::recipe::RecipeOp;
    use std::collections::{BTreeMap, HashMap};

    pub enum Forward { Covered(u32), Unknown }

    /// A guest memory by byte, with the failures and the forwarded words a test asks for.
    #[derive(Default)]
    pub struct Memory {
        pub bytes: BTreeMap<u64, u8>,
        /// A copy that touches this byte fails.
        pub errors: HashMap<u64, GuestCopyError>,
        pub forward: HashMap<u64, Forward>,
        /// Every word is `Unknown` to the forward layer.
        pub all_unknown: bool,
        /// The cause an all-unknown answer names (a stand-in for the thread's local copy).
        pub unknown_cause: Option<LocalCause>,
        /// Ask the real forward layer, which on this thread cannot serve.
        pub real_forward: bool,
        pub copies: usize,
        /// After the nth copy, change this byte: a write that lands between two reads.
        pub flip: Option<(usize, u64)>,
    }

    impl Memory {
        pub fn put(&mut self, address: u64, bytes: &[u8]) {
            for (i, &byte) in bytes.iter().enumerate() {
                self.bytes.insert(address + i as u64, byte);
            }
        }

        pub fn put16(&mut self, address: u64, value: u16) {
            self.put(address, &value.to_le_bytes());
        }

        pub fn put32(&mut self, address: u64, value: u32) {
            self.put(address, &value.to_le_bytes());
        }

        pub fn put64(&mut self, address: u64, value: u64) {
            self.put(address, &value.to_le_bytes());
        }

        pub fn dword(&self, address: u64) -> Option<u32> {
            let bytes: Vec<u8> = (0..4).map(|i| self.bytes.get(&(address + i)).copied()).collect::<Option<_>>()?;
            Some(u32::from_le_bytes(bytes.try_into().unwrap()))
        }
    }

    impl GuestWords for Memory {
        fn copy(&mut self, address: u64, out: &mut [u8]) -> Result<(), GuestCopyError> {
            self.copies += 1;
            for (i, slot) in out.iter_mut().enumerate() {
                let at = address + i as u64;
                if let Some(error) = self.errors.get(&at) { return Err(*error); }
                *slot = *self.bytes.get(&at).ok_or(GuestCopyError::Table)?;
            }
            if let Some((after, at)) = self.flip {
                if self.copies == after { *self.bytes.get_mut(&at).unwrap() ^= 1; }
            }
            Ok(())
        }

        fn forwarded(&mut self, address: u64, guest: u32) -> PacketWord {
            if self.real_forward { return crate::gpu::forward::packet_word(address, guest); }
            if self.all_unknown { return PacketWord::Unknown; }
            match self.forward.get(&address) {
                Some(Forward::Covered(word)) => PacketWord::Covered(*word),
                Some(Forward::Unknown) => PacketWord::Unknown,
                None => PacketWord::Uncovered,
            }
        }

        fn forwarded_cause(&mut self, address: u64, guest: u32) -> (PacketWord, Option<LocalCause>) {
            let word = self.forwarded(address, guest);
            let cause = if matches!(word, PacketWord::Unknown) { self.unknown_cause } else { None };
            (word, cause)
        }
    }

    pub const ROOT: u64 = 0x10_0000;
    pub const ENTRY: u64 = 0x7000_0000;
    pub const START: u32 = 0x77;
    const A: u64 = 0x20_0000;
    const B: u64 = 0x30_0000;
    const C: u64 = 0x40_0000;

    /// The guest memory of the family fixture: the root's three pointers and what they reach.
    pub fn family_memory() -> Memory {
        let mut memory = Memory::default();
        memory.put64(ROOT, A);
        memory.put64(ROOT + 8, B);
        memory.put64(ROOT + 0x10, C);
        for i in 0..16 { memory.put32(B + 0xc0 + 4 * i, 0xb000 + i as u32); }
        memory.put32(B + 0x1c0, 0xc000);
        memory.put32(B + 0x1c4, 0xc001);
        for i in 0..4 {
            memory.put32(A + 0x10 + 4 * i, 0xd0 + i as u32);
            memory.put32(C + 0x10 + 4 * i, 0xe0 + i as u32);
        }
        memory
    }

    pub fn family_user() -> UserWords {
        UserWords { count: 3, root: Some((0, [ROOT as u32, (ROOT >> 32) as u32])), instance: Some((2, START)) }
    }

    fn evaluate(memory: &mut Memory, stage: &LoweredStage, user: UserWords) -> (Result<(), Refusal>, PartWords, Tally) {
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        let PartWords { values, reads } = &mut words;
        let mut cx = Cx { mem: memory, log: reads, tally: &mut tally };
        let result = evaluate_stage(&mut cx, StageEval { stage, entry: ENTRY, user }, values, 0, false);
        (result, words, tally)
    }

    /// What the old arm's fill (shaders.rs, `sgpr_data` and the loads of `rd`) makes of a stage, over
    /// the same recipe: all 32 user words, each load through its chain, the code base. The old
    /// reader's `u32` fails on an unaligned or unreadable dword.
    fn old_fill(memory: &Memory, stage: &LoweredStage, user: &[u32; 32]) -> Option<(Vec<u32>, Vec<Vec<u32>>)> {
        fn ptr(memory: &Memory, stage: &LoweredStage, user: &[u32; 32], p: PtrRef) -> Option<u64> {
            match p {
                PtrRef::UserPtr(i) => Some(u64::from(*user.get(i as usize)?) | u64::from(*user.get(i as usize + 1)?) << 32),
                PtrRef::Pc(o) => Some(ENTRY + o),
                PtrRef::Mem(parent, off) => {
                    let base = ptr(memory, stage, user, stage.pointers[parent as usize])? + u64::from(off);
                    Some(u64::from(u32_at(memory, base)?) | u64::from(u32_at(memory, base + 4)?) << 32)
                }
            }
        }
        fn u32_at(memory: &Memory, address: u64) -> Option<u32> {
            if address % 4 != 0 { return None; }
            memory.dword(address)
        }
        let eval = |src: Src| -> Option<u32> {
            Some(match src {
                Src::User(k) => user[k as usize],
                Src::Const(value) => value,
                Src::Load { ptr: p, byte } => u32_at(memory, ptr(memory, stage, user, p)? + u64::from(byte))?,
                Src::PtrLo(p, bias) => (ptr(memory, stage, user, p)? + u64::from(bias)) as u32,
                Src::PtrHi(p, bias) => ((ptr(memory, stage, user, p)? + u64::from(bias)) >> 32) as u32,
                Src::CodeBase { high } => if high { (ENTRY >> 32) as u32 } else { ENTRY as u32 },
                Src::Info { .. } => 0,
            })
        };
        let mut block = vec![0u32; usize::from(stage.dwords)];
        for word in &*stage.words {
            block[usize::from(word.dst)] = eval(word.src)?;
        }
        let descriptors = stage.resources.iter()
            .map(|resource| resource.words.iter().map(|&src| eval(src)).collect::<Option<Vec<u32>>>())
            .collect::<Option<Vec<_>>>()?;
        Some((block, descriptors))
    }

    #[test]
    fn a_family_stage_takes_its_block_and_descriptors_from_the_record_and_the_guest() {
        let stage = family::stage();
        let mut memory = family_memory();
        let (result, words, tally) = evaluate(&mut memory, &stage, family_user());
        assert_eq!(result, Ok(()));
        let mut expected = vec![0u32; 31];
        expected[..3].copy_from_slice(&[ROOT as u32, (ROOT >> 32) as u32, START]);
        for i in 0..16 { expected[3 + i] = 0xb000 + i as u32; }
        expected[19] = 0xc000;
        expected[20] = 0xc001;
        // The resolver's info words, 21 to 28, are not the evaluator's: they stay zero.
        expected[29] = ENTRY as u32;
        expected[30] = (ENTRY >> 32) as u32;
        assert_eq!(words.sgpr(0, false), Some(&expected[..]));
        assert_eq!(words.descriptor(0, false, 0), Some((0, &[0xd0, 0xd1, 0xd2, 0xd3][..])));
        assert_eq!(words.descriptor(0, false, 1), Some((1, &[0xe0, 0xe1, 0xe2, 0xe3][..])));
        assert_eq!((words.descriptor(0, false, 2), words.sgpr(0, true), words.sgpr(1, false)), (None, None, None));
        // Three pointers, two groups of loads and one group for each V#: seven reads, none for the
        // root, the start instance or the code base.
        assert_eq!((tally.guest_reads, tally.read_bytes, tally.slot_reads, words.reads.len()), (7, 3 * 8 + 64 + 8 + 16 + 16, 0, 7));
        assert_eq!(memory.copies, 7);
        // The root pair (twice through the pointer, once as words), the instance, the code base.
        assert_eq!(tally.record_words, 7);
    }

    #[test]
    fn the_evaluator_equals_the_old_fill_over_the_same_recipe() {
        use RecipeOp::*;
        let row = family::row;
        // A second recipe with the other sources: the program's own address, a constant, a user word
        // and a pointer plus a bias as descriptor words.
        let rows = vec![
            row(Stage, 1, 3 << 16, 0b111, 40), row(Sgpr, 0, 7, 0, 38),
            row(UserPointer, 0, 0, 0, 0), row(PcPointer, 0, 0x40, 0, 0), row(MemoryPointer, 0, 3, 0x10, 0),
            row(Load, 0, 4, 4, 3 | 2 << 16),
            row(Resource, 0x20, 0, 30, 0),
            row(Constant, 0, 0xdead, 0, 0), row(UserWord, 0, 2, 0, 0), row(PointerLow, 0, 2, 8, 0), row(PointerHigh, 0, 2, 8, 0),
            row(Binding, 0, 1, 0, 1),
        ];
        let mixed = lower_stage(&rows, &family::spec(3), Some(&[ResourceWriteBits { written: false, global: Some(false) }]), 1).unwrap();
        let mut memory = family_memory();
        memory.put64(ENTRY + 0x50, B);
        memory.put32(B + 4, 0x1111);
        memory.put32(B + 8, 0x2222);
        let mut user = [0u32; 32];
        user[..3].copy_from_slice(&[ROOT as u32, (ROOT >> 32) as u32, START]);
        for stage in [family::stage(), mixed] {
            let (result, words, _) = evaluate(&mut memory, &stage, family_user());
            assert_eq!(result, Ok(()));
            let (block, descriptors) = old_fill(&memory, &stage, &user).unwrap();
            // The old fill leaves the resolver's info words zero until it binds; so does the evaluator.
            assert_eq!(words.sgpr(0, false), Some(&block[..]));
            for (i, descriptor) in descriptors.iter().enumerate() {
                assert_eq!(words.descriptor(0, false, i).map(|(_, words)| words), Some(&descriptor[..]));
            }
        }
        // An unreadable word: the evaluator refuses (the oracle models the old reader's miss as None).
        let mut unmapped = family_memory();
        unmapped.bytes.remove(&(B + 0xc0));
        assert_eq!(evaluate(&mut unmapped, &family::stage(), family_user()).0, Err(Refusal::BindRead));
        assert!(old_fill(&unmapped, &family::stage(), &user).is_none());
    }

    /// The three real saved programs of the uniform SGPR round (a boot's store), pinned by sha256: each
    /// is a vertex and a pixel stage whose recipe saves a uniform block with no push constant.
    const SAVED: [(u64, &str, &[u8], &str); 6] = [
        (0x5c2a276e9ef02aae, "vs", include_bytes!("fixtures/sgpr_uniform/5c2a276e9ef02aae-vs.bin"), "5bdbcba04f341f69a93b76cec7be038a923a5e5653c8913050511028b85e96e8"),
        (0x5c2a276e9ef02aae, "fs", include_bytes!("fixtures/sgpr_uniform/5c2a276e9ef02aae-fs.bin"), "6df0eca750447356424aad4da3bafd3f0945b1360cb41459eca011ab2ea35ad7"),
        (0x634b8fe1a65a5ef5, "vs", include_bytes!("fixtures/sgpr_uniform/634b8fe1a65a5ef5-vs.bin"), "2907cc91ee835e86db8f988eeaa8d45ad9c6a85cc1aa4bd9e63c9250a8ebaf2b"),
        (0x634b8fe1a65a5ef5, "fs", include_bytes!("fixtures/sgpr_uniform/634b8fe1a65a5ef5-fs.bin"), "7a4b04df9bc45f48f637ac539ccf690a8a491e4078c6d507d49617337dc4f0ae"),
        (0xffc83c1905b27306, "vs", include_bytes!("fixtures/sgpr_uniform/ffc83c1905b27306-vs.bin"), "44a53eb9bc5c2a8bf9347f6b7511faf0ade69d48b685b21ada910cb9afc63cc9"),
        (0xffc83c1905b27306, "fs", include_bytes!("fixtures/sgpr_uniform/ffc83c1905b27306-fs.bin"), "08e0f99884bab220044844a817681cbee27d6f4aa1513399c8be59d74528213f"),
    ];

    /// The layout of each saved stage (the trace's table): the row `A7 STORE_LOWERED_SGPR` prints, one per stage.
    const SAVED_ROWS: [&str; 6] = [
        "A7 STORE_LOWERED_SGPR prog=5c2a276e9ef02aae stage=vs iface=uniform binding=0 dwords=98 range=400 code_base=80 users=3",
        "A7 STORE_LOWERED_SGPR prog=5c2a276e9ef02aae stage=fs iface=uniform binding=32 dwords=71 range=288 code_base=57 users=2",
        "A7 STORE_LOWERED_SGPR prog=634b8fe1a65a5ef5 stage=vs iface=uniform binding=0 dwords=86 range=352 code_base=72 users=3",
        "A7 STORE_LOWERED_SGPR prog=634b8fe1a65a5ef5 stage=fs iface=uniform binding=32 dwords=38 range=160 code_base=32 users=0",
        "A7 STORE_LOWERED_SGPR prog=ffc83c1905b27306 stage=vs iface=uniform binding=0 dwords=86 range=352 code_base=72 users=3",
        "A7 STORE_LOWERED_SGPR prog=ffc83c1905b27306 stage=fs iface=uniform binding=32 dwords=38 range=160 code_base=32 users=0",
    ];

    fn sha256(bytes: &[u8]) -> String {
        let mut sha = dsconfig::sha::Sha256::new().unwrap();
        sha.update(bytes).unwrap();
        dsconfig::sha::hex(&sha.finish().unwrap())
    }

    /// A guest memory that serves every dword the stage's chains and loads read: each memory pointer's
    /// cell holds a pointer into an arena of its own, every other dword a value made from its address.
    fn saved_memory(stage: &LoweredStage, user: &[u32; 32]) -> Memory {
        let mut memory = Memory::default();
        let mut values: Vec<u64> = Vec::new();
        for (i, &p) in stage.pointers.iter().enumerate() {
            let value = match p {
                PtrRef::UserPtr(k) => u64::from(user[k as usize]) | u64::from(user[k as usize + 1]) << 32,
                PtrRef::Pc(offset) => ENTRY + offset,
                PtrRef::Mem(parent, byte) => {
                    let target = 0x1000_0000 + 0x10_0000 * i as u64;
                    memory.put64(values[parent as usize] + u64::from(byte), target);
                    target
                }
            };
            values.push(value);
        }
        let fill = |address: u64, memory: &mut Memory| {
            if memory.dword(address).is_none() {
                memory.put32(address, (address as u32 ^ 0x5a5a_0000).wrapping_mul(0x9e37_79b1) | 1);
            }
        };
        let pointer_of = |src: Src| match src {
            Src::Load { ptr, byte } => stage.pointers.iter().position(|&known| known == ptr).map(|i| values[i] + u64::from(byte)),
            _ => None,
        };
        for word in stage.words.iter().map(|word| word.src).chain(stage.resources.iter().flat_map(|resource| resource.words.iter().copied())) {
            if let Some(address) = pointer_of(word) { fill(address, &mut memory); }
        }
        memory
    }

    #[test]
    fn the_three_saved_uniform_programs_lower_and_the_evaluator_equals_the_old_fill() {
        use super::super::plan::SgprIface;
        use super::super::store::recipe::RecipeRow;
        let mut checked = 0;
        for (&(program, name, bytes, sha), expected) in SAVED.iter().zip(SAVED_ROWS) {
            // The fixture is the very file the boot saved.
            assert_eq!(sha256(bytes), sha, "{program:016x} {name}");
            let rows: Vec<RecipeRow> = super::super::store::saved_rows(bytes).unwrap();
            let head = rows[0];
            // The recipe's own facts, as `store::recipe::validate` ties them to the spec.
            let (pixel, users, base) = (head.flags & 0xff == 16, head.a >> 16, head.a & 0xffff);
            assert_eq!(head.flags >> 8, 1, "sgpr_ubo");
            assert_eq!((rows[1].flags, rows[1].b), (1, u32::MAX), "a uniform block, no push constant");
            let mut spec = family::spec(users as u16);
            spec.user_base = base as u16;
            spec.base_instance_sgpr = None;
            if pixel { spec.stage = rdna::translate::Stage::Fragment; }
            let bits: Vec<ResourceWriteBits> = rows.iter().filter(|row| row.op == RecipeOp::Resource).map(|row| ResourceWriteBits {
                written: row.flags & 0x10 != 0,
                global: match row.flags & 3 { 0 => Some(false), 3 => Some(true), _ => None },
            }).collect();
            // The store lowers it, whatever the stage (the first stage refused before).
            let stage = lower_stage(&rows, &spec, Some(&bits), program).unwrap();
            assert_eq!(stage.iface, SgprIface::Uniform);
            assert_eq!(stage.layout_row(program, name), expected);
            // The block's words and every descriptor, from the record and guest memory, and from the old fill.
            let mut user = [0u32; 32];
            user[..2].copy_from_slice(&[ROOT as u32, (ROOT >> 32) as u32]);
            let mut words = UserWords { count: users as u8, root: (users >= 2).then_some((0, [user[0], user[1]])), instance: None };
            if users >= 3 {
                user[2] = START;
                words.instance = Some((2, START));
            }
            let mut memory = saved_memory(&stage, &user);
            let (result, out, _) = evaluate(&mut memory, &stage, words);
            assert_eq!(result, Ok(()), "{program:016x} {name}");
            let (block, descriptors) = old_fill(&memory, &stage, &user).unwrap_or_else(|| panic!("{program:016x} {name}: the old fill reads a dword the memory lacks"));
            let evaluated = out.sgpr(0, false).unwrap();
            assert_eq!(evaluated.len(), usize::from(stage.dwords));
            for word in stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })) {
                let dst = usize::from(word.dst);
                assert_eq!(evaluated[dst], block[dst], "{program:016x} {name} dword {dst}");
                checked += 1;
            }
            // The resolver's words stay zero in both until the bind.
            for word in stage.words.iter().filter(|word| matches!(word.src, Src::Info { .. })) {
                assert_eq!((evaluated[usize::from(word.dst)], block[usize::from(word.dst)]), (0, 0));
            }
            assert_eq!(stage.sgpr_words.len(), stage.words.iter().filter(|word| !matches!(word.src, Src::Info { .. })).count());
            for (i, descriptor) in descriptors.iter().enumerate() {
                assert_eq!(out.descriptor(0, false, i).map(|(_, words)| words), Some(&descriptor[..]), "{program:016x} {name} resource {i}");
            }
            // The block's range is whole uvec4s, inside what the ring hands out.
            assert_eq!((stage.block_range() % 16, u32::from(stage.dwords) * 4 <= stage.block_range()), (0, true));
        }
        // Users, loads and the code base of the six stages: 41 + 21 + 2 * (37 + 2).
        assert_eq!(checked, 140);
    }

    #[test]
    fn the_old_fill_this_oracle_copies_is_still_in_shaders() {
        let text = include_str!("../shaders.rs");
        for line in [
            "sgpr_data.extend_from_slice(user);",
            "sgpr_data.resize(translate::SGPR_DATA_USER as usize, 0);",
            "let base = rd.chain(tr.plan.chain_ids.get(j).copied().unwrap_or(u32::MAX), &l.ptr, user);",
            "if !rd.read_into(b + l.offset as u64, &mut sgpr_data[start..]) {",
            "sgpr_data[cb] = addr as u32;",
            "sgpr_data[cb + 1] = (addr >> 32) as u32;",
            "Ptr::Pc(o) => Some(self.code_base + *o),",
            "let v = (self.u32(base)? as u64) | ((self.u32(base + 4)? as u64) << 32);",
            "Ptr::User(i) => Some((*user.get(*i as usize)? as u64) | ((*user.get(*i as usize + 1)? as u64) << 32)),",
        ] {
            assert!(text.contains(line), "shaders.rs no longer has: {line}");
        }
    }

    #[test]
    fn a_failed_read_refuses_by_name_and_is_never_a_value() {
        let stage = family::stage();
        let load = B + 0xc0;
        let cases = [
            (GuestCopyError::Table, Refusal::BindRead), (GuestCopyError::Fault, Refusal::BindRead),
            (GuestCopyError::Armed, Refusal::BindRead), (GuestCopyError::Generation, Refusal::BindUnknown),
        ];
        for (error, refusal) in cases {
            let mut memory = family_memory();
            memory.errors.insert(load + 4, error);
            let (result, _, tally) = evaluate(&mut memory, &stage, family_user());
            assert_eq!(result, Err(refusal), "{error:?}");
            assert_eq!(tally.held_pages, u64::from(error == GuestCopyError::Armed));
        }
        // A pointer hop that fails stops the chain: nothing after it is read.
        let mut memory = family_memory();
        memory.errors.insert(ROOT + 8, GuestCopyError::Fault);
        assert_eq!(evaluate(&mut memory, &stage, family_user()).0, Err(Refusal::BindRead));
        assert_eq!(memory.copies, 1);
        // An unaligned pointer is not read at all (the old reader's `u32` fails it too).
        let mut memory = family_memory();
        memory.put64(ROOT + 8, B + 2);
        let (result, _, tally) = evaluate(&mut memory, &stage, family_user());
        assert_eq!((result, tally.guest_reads), (Err(Refusal::BindRead), 1));
        // A zero pointer reaches no mapped memory.
        let mut memory = family_memory();
        memory.put64(ROOT, 0);
        assert_eq!(evaluate(&mut memory, &stage, family_user()).0, Err(Refusal::BindRead));
    }

    #[test]
    fn forwarded_words_refuse_and_a_thread_that_cannot_serve_refuses_too() {
        let stage = family::stage();
        // A covered word: counted, and refused until the C1 row for these words passes.
        assert!(!WORDS_FORWARD_APPROVED);
        let mut memory = family_memory();
        memory.forward.insert(B + 0xc4, Forward::Covered(0x5555));
        let (result, _, tally) = evaluate(&mut memory, &stage, family_user());
        assert_eq!((result, tally.forwarded, tally.overlay_unknown), (Err(Refusal::BindOverlay), 1, 0));
        // A word the forward layer cannot answer for.
        let mut memory = family_memory();
        memory.forward.insert(ROOT + 8, Forward::Unknown);
        let (result, _, tally) = evaluate(&mut memory, &stage, family_user());
        assert_eq!((result, tally.forwarded, tally.overlay_unknown), (Err(Refusal::BindOverlay), 0, 1));
        // The real forward layer on a thread where it is not on (`HERE` is not 1) cannot serve:
        // the read refuses, it does not pass the guest's word.
        let mut memory = family_memory();
        memory.real_forward = true;
        let (result, _, tally) = evaluate(&mut memory, &stage, family_user());
        assert_eq!((result, tally.overlay_unknown), (Err(Refusal::BindOverlay), 1));
    }

    #[test]
    fn a_user_word_the_record_does_not_give_is_unsourced() {
        let stage = family::stage();
        // No instance: word 2 has no source.
        let user = UserWords { instance: None, ..family_user() };
        let (result, _, tally) = evaluate(&mut family_memory(), &stage, user);
        assert_eq!((result, tally.user_unsourced), (Err(Refusal::ProgramInterface), 1));
        // No root.
        let user = UserWords { root: None, ..family_user() };
        let (result, _, tally) = evaluate(&mut family_memory(), &stage, user);
        assert_eq!((result, tally.user_unsourced), (Err(Refusal::ProgramInterface), 1));
        // A root pair that sits at words 1 and 2 leaves word 0 unsourced.
        let user = UserWords { root: Some((1, [0, 0])), instance: None, ..family_user() };
        assert_eq!(evaluate(&mut family_memory(), &stage, user).0, Err(Refusal::ProgramInterface));
    }

    #[test]
    fn loads_group_by_pointer_and_adjacency_up_to_one_copy_of_sixteen() {
        let load = |ptr, byte| Word::Load { ptr, byte };
        let words = |list: &[(u16, Word)]| list.iter().map(|&(dst, src)| SgprWord { dst, src }).collect::<Vec<_>>();
        let pointers = [PtrRef::UserPtr(0), PtrRef::Mem(0, 0)];
        let reads = |list: &[SgprWord]| read_count(&pointers, list, std::iter::empty());
        // Consecutive block words from consecutive memory of one pointer: one copy.
        let run = (0..4).map(|i| (3 + i, load(1, 8 + 4 * u32::from(i)))).collect::<Vec<_>>();
        assert_eq!(sgpr_group(&words(&run), 0), 4);
        assert_eq!(reads(&words(&run)), 1 + 1);
        // A gap in the block, in the memory, or another pointer starts another.
        for broken in [(8, load(1, 24)), (7, load(1, 40)), (7, load(0, 24))] {
            let mut list = run.clone();
            list.push(broken);
            assert_eq!(reads(&words(&list)), 1 + 2, "{broken:?}");
        }
        // Twenty dwords are two copies: one covers at most sixteen.
        let long = (0..20).map(|i| (3 + i, load(1, 4 * u32::from(i)))).collect::<Vec<_>>();
        assert_eq!((sgpr_group(&words(&long), 0), reads(&words(&long))), (16, 1 + 2));
        // Words that are not loads read nothing.
        assert_eq!(reads(&words(&[(0, Word::User(0)), (1, Word::Const(5)), (2, Word::CodeBase { high: false })])), 1);
    }

    #[test]
    fn the_state_run_path_refuses_every_recipe_source() {
        let fixture = Fixture::new(1);
        for word in [Word::User(0), Word::Load { ptr: 0, byte: 0 }, Word::CodeBase { high: true }, Word::Const(1),
            Word::PtrLo { ptr: 0, bias: 0 }, Word::PtrHi { ptr: 0, bias: 0 }]
        {
            assert_eq!(lower_word(&fixture.runs[0], DerivedRun::default(), word), Err(NotOwned::reason("program_interface")), "{word:?}");
        }
        // The extended words never reach the proven mapping of the old sources.
        assert!(plan::to_word(Src::User(0)).is_none());
    }

    #[test]
    fn the_part_words_keep_their_room_across_parts() {
        let stage = family::stage();
        let mut words = PartWords::default();
        let mut tally = Tally::default();
        for _ in 0..2 {
            words.clear();
            let mut memory = family_memory();
            let PartWords { values, reads } = &mut words;
            let mut cx = Cx { mem: &mut memory, log: reads, tally: &mut tally };
            evaluate_stage(&mut cx, StageEval { stage: &stage, entry: ENTRY, user: family_user() }, values, 0, false).unwrap();
            assert_eq!((words.stage_count(), words.reads.len()), (1, 7));
        }
    }

    #[test]
    fn the_median_comes_from_the_log_two_buckets() {
        let mut hist = Hist::default();
        for ticks in [0, 1, 2, 3, 3, 100] { hist.add(ticks); }
        assert_eq!((hist.buckets[0], hist.buckets[1], hist.buckets[2], hist.buckets[7], hist.max), (1, 1, 3, 1, 100));
        let totals = HistTotals::new();
        totals.add(&hist);
        // The median (the third of six) is in the bucket of 2 and 3: its upper bound is 3.
        assert_eq!(totals.median_max(), (3, 100));
        assert_eq!(HistTotals::new().median_max(), (0, 0));
    }
}
