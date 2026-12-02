//! Selected watch rows and bounded title mesh lifecycle evidence.

use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};

use super::{Bank, CURSOR, DETAIL, DETAIL_EPOCH, DETAIL_RECORD, HISTORY, HISTORY_EPOCH, PAGE_ROWS, Row,
    STORAGE, Tag, U, Writer, group, history_epoch, now, writer_for};

const HISTORY_EXAMPLES: usize = 4;
const HISTORY_PAGES_PER_EXAMPLE: usize = 4;
const DETAIL_SLOTS: usize = super::CAPTURE_SLICES * super::EXAMPLES_PER_SLICE;
const CANDIDATES: usize = 4096;
const PROBES: usize = 6;
pub(super) const MESH_READY: u64 = 0x100;
const MESH_FIRST_USE: u64 = 0x101;
const MESH_INVALIDATED: u64 = 0x102;
const MESH_STREAMS: u64 = 0x103;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Example {
    Static = 0,
    LateLod,
    Skin,
    MaterialFirst,
    MaterialSecond,
    DifferentBinding,
    CpuList,
    CopyFill,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Object {
    id: u64,
    generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WatchPermit {
    boot_epoch: u64,
    bank_epoch: u32,
    continuity: u32,
    bank: usize,
    slice: usize,
    example: Example,
    object: Object,
    chain_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WatchHandle {
    permit: WatchPermit,
    row: u64,
    tag: Tag,
}

struct Claim<'a, T> {
    source: &'a Cell<T>,
}

impl<T> Drop for Claim<'_, T> {
    fn drop(&mut self) { self.source.busy.store(false, Release); }
}

impl<T> std::ops::Deref for Claim<'_, T> {
    type Target = T;

    fn deref(&self) -> &T { unsafe { &*self.source.value.get() } }
}

impl<T> std::ops::DerefMut for Claim<'_, T> {
    fn deref_mut(&mut self) -> &mut T { unsafe { &mut *self.source.value.get() } }
}

struct Cell<T> {
    busy: AtomicBool,
    value: UnsafeCell<T>,
}

// One successful claim grants access. Claims release before any other writer can enter.
unsafe impl<T: Send> Sync for Cell<T> {}

impl<T> Cell<T> {
    fn new(value: T) -> Self {
        Self { busy: AtomicBool::new(false), value: UnsafeCell::new(value) }
    }

    fn claim(&self) -> Option<Claim<'_, T>> {
        self.busy.compare_exchange(false, true, Acquire, Relaxed).ok().map(|_| Claim { source: self })
    }
}

#[derive(Default)]
struct Stats {
    seen: AtomicU64,
    counted_only: AtomicU64,
    incomplete: AtomicU64,
    required_drop: AtomicU64,
}

impl Stats {
    fn clear(&self) {
        for value in [&self.seen, &self.counted_only, &self.incomplete, &self.required_drop] {
            value.store(0, Relaxed);
        }
    }
}

#[derive(Default)]
struct QuotaState {
    permit: Option<WatchPermit>,
    used: usize,
}

struct Quota {
    state: Cell<QuotaState>,
    stats: Stats,
    committed: AtomicUsize,
}

impl Quota {
    fn new() -> Self {
        Self { state: Cell::new(QuotaState::default()), stats: Stats::default(), committed: AtomicUsize::new(0) }
    }

    fn claim(&self) -> Option<Claim<'_, QuotaState>> {
        let claim = self.state.claim();
        if claim.is_none() {
            self.stats.required_drop.fetch_add(1, Relaxed);
        }
        claim
    }
}

#[derive(Clone, Copy, Default)]
struct Factory {
    interval: u32,
    start: u64,
    output_tick: u64,
    wrapper: u64,
    stream: u64,
    slot: u64,
    entry_rsp: u64,
    actor: (u64, u64),
    payload: u64,
}

#[derive(Clone, Copy)]
struct Ready {
    factory: Factory,
    object: Object,
    tick: u64,
    first_use: Option<u64>,
    state: u8,
    error: u32,
    watch: Option<WatchHandle>,
}

#[derive(Default)]
struct Mesh {
    candidate: Option<Factory>,
    ready: Option<Ready>,
    reused: bool,
}

struct Keyed<T> {
    key: AtomicU64,
    tainted: AtomicBool,
    cell: Cell<T>,
}

struct Table<T> {
    slots: Box<[Keyed<T>]>,
}

impl<T: Default> Table<T> {
    fn new() -> Self {
        let slots = (0..CANDIDATES).map(|_| Keyed {
            key: AtomicU64::new(0), tainted: AtomicBool::new(false), cell: Cell::new(T::default()),
        }).collect();
        Self { slots }
    }

    fn find(&self, key: u64, insert: bool) -> Option<&Keyed<T>> {
        if key == 0 { return None; }
        let home = ((key ^ (key >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize;
        for probe in 0..PROBES {
            let slot = &self.slots[(home + probe) & (CANDIDATES - 1)];
            let stored = slot.key.load(Acquire);
            if stored == key { return Some(slot); }
            if stored == 0 {
                if !insert { return None; }
                match slot.key.compare_exchange(0, key, AcqRel, Acquire) {
                    Ok(_) => return Some(slot),
                    Err(actual) if actual == key => return Some(slot),
                    Err(_) => {}
                }
            }
        }
        None
    }
}

impl<T> Keyed<T> {
    fn claim(&self) -> Option<Claim<'_, T>> {
        let claim = self.cell.claim();
        if claim.is_none() {
            self.tainted.store(true, Release);
        }
        claim
    }
}

#[derive(Default)]
struct Lifecycle {
    input: AtomicU64,
    output: AtomicU64,
    published: AtomicU64,
    first_use: AtomicU64,
    invalidated: AtomicU64,
    reuse: AtomicU64,
    before_ready: AtomicU64,
    missing: AtomicU64,
    busy_or_full: AtomicU64,
}

struct Store {
    boot_epoch: u64,
    generation: AtomicU64,
    chain: AtomicU64,
    history: [Quota; HISTORY_EXAMPLES],
    detail: [Quota; DETAIL_SLOTS],
    factory: Table<Factory>,
    meshes: Table<Mesh>,
    life: Lifecycle,
}

static WATCHES: OnceLock<Store> = OnceLock::new();

pub(super) fn start(boot_epoch: u64) {
    let _ = WATCHES.set(Store {
        boot_epoch,
        generation: AtomicU64::new(1),
        chain: AtomicU64::new(1),
        history: std::array::from_fn(|_| Quota::new()),
        detail: std::array::from_fn(|_| Quota::new()),
        factory: Table::new(),
        meshes: Table::new(),
        life: Lifecycle::default(),
    });
}

impl WatchPermit {
    fn first_page(self) -> usize {
        if self.bank == HISTORY { self.example as usize * HISTORY_PAGES_PER_EXAMPLE }
        else { self.slice * super::EXAMPLES_PER_SLICE + self.example as usize }
    }

    fn capacity(self) -> usize {
        if self.bank == HISTORY { HISTORY_PAGES_PER_EXAMPLE * PAGE_ROWS } else { PAGE_ROWS }
    }

    fn is_current(self, boot_epoch: u64) -> bool {
        self.boot_epoch == boot_epoch && self.object.id != 0 && self.object.id != U
            && self.object.generation != 0 && self.object.generation != U && self.chain_id != 0
            && self.continuity != 0 && self.continuity == HISTORY_EPOCH.load(SeqCst)
            && if self.bank == HISTORY { self.bank_epoch == self.continuity }
               else { self.bank_epoch == DETAIL_EPOCH.load(SeqCst) }
    }
}

struct Live<'a>(&'a Writer, usize);

impl Drop for Live<'_> {
    fn drop(&mut self) { self.0.live[self.1].store(0, Release); }
}

struct Rows<'a> {
    permit: WatchPermit,
    bank: &'a Bank,
    writer: usize,
    first_seq: u32,
    tick: u64,
    _live: Live<'a>,
}

impl<'a> Rows<'a> {
    fn reserve(store: &Store, permit: WatchPermit, count: usize) -> Option<Self> {
        let storage = STORAGE.get()?;
        let mut cursor = CURSOR.with(std::cell::Cell::get);
        if cursor.writer == super::NO_SLOT {
            cursor.writer = writer_for(storage, permit.bank, permit.bank_epoch, false)?;
        }
        let writer = &storage.writers[cursor.writer];
        if writer.live[permit.bank].compare_exchange(0, permit.bank_epoch, SeqCst, Relaxed).is_err() {
            return None;
        }
        let live = Live(writer, permit.bank);
        if !permit.is_current(store.boot_epoch) { return None; }
        let first_seq = cursor.seq.checked_add(1)?;
        cursor.seq = cursor.seq.checked_add(u32::try_from(count).ok()?)?;
        CURSOR.with(|c| c.set(cursor));
        Some(Self { permit, bank: &storage.banks[permit.bank], writer: cursor.writer,
            first_seq, tick: now(), _live: live })
    }

    fn id(&self, index: usize) -> u64 {
        ((self.writer as u64 + 1) << 56) | ((self.permit.bank as u64) << 55)
            | (u64::from(self.permit.bank_epoch) << 32) | u64::from(self.first_seq + index as u32)
    }

    fn put(&self, used: usize, index: usize, tag: Tag, parent: u64, w: [u64; 8]) {
        let offset = used + index;
        let page = &self.bank.pages[self.permit.first_page() + offset / PAGE_ROWS];
        let row = Row { tick: self.tick, id: self.id(index), parent, w,
            epoch: self.permit.bank_epoch, tag: tag as u16, writer: self.writer as u16 };
        // The quota claim covers these pages. The quota publishes the completed range.
        unsafe { (*page.rows[offset % PAGE_ROWS].get()).write(row) };
    }
}

fn root_tag(bank: usize, tag: Tag) -> bool {
    if bank == HISTORY { matches!(tag, Tag::Publish | Tag::Lifetime) }
    else { matches!(tag, Tag::Upper | Tag::Root | Tag::Packet | Tag::Identity) }
}

fn child_tag(permit: WatchPermit, tag: Tag) -> bool {
    if permit.bank == HISTORY {
        matches!(tag, Tag::Identity | Tag::Words | Tag::Lifetime | Tag::Gap)
    } else {
        !matches!(tag, Tag::Flip | Tag::Submit)
    }
}

fn begin_watch_root(store: &Store, quota: &Quota, permit: WatchPermit, tag: Tag,
    fields: [u64; 8], definition: Option<(u64, &[u64])>) -> Option<WatchHandle>
{
    if !permit.is_current(store.boot_epoch) || !root_tag(permit.bank, tag) {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return None;
    }
    let mut state = quota.claim()?;
    if !permit.is_current(store.boot_epoch) {
        return None;
    }
    if permit.bank == DETAIL && state.permit.is_some_and(|old| old.bank_epoch != permit.bank_epoch) {
        *state = QuotaState::default();
        quota.committed.store(0, Release);
    }
    if state.permit.is_some() {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return None;
    }
    let count = 1 + definition.map_or(0, |(_, words)| words.len().div_ceil(5));
    if count > permit.capacity() {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        quota.stats.required_drop.fetch_add(1, Relaxed);
        return None;
    }
    let Some(rows) = Rows::reserve(store, permit, count) else {
        quota.stats.required_drop.fetch_add(1, Relaxed);
        if definition.is_some() {
            quota.stats.incomplete.fetch_add(1, Relaxed);
        }
        return None;
    };
    rows.put(0, 0, tag, 0, fields);
    if let Some((kind, words)) = definition {
        put_definition(&rows, 0, 1, rows.id(0), kind, words);
    }
    state.permit = Some(permit);
    state.used = count;
    quota.committed.store(count, Release);
    Some(WatchHandle { permit, row: rows.id(0), tag })
}

fn put_definition(rows: &Rows<'_>, used: usize, start: usize, parent: u64, kind: u64, words: &[u64]) {
    for (i, chunk) in words.chunks(5).enumerate() {
        let mut fields = [U; 8];
        fields[..3].copy_from_slice(&[kind, (i * 5) as u64, chunk.len() as u64]);
        fields[3..3 + chunk.len()].copy_from_slice(chunk);
        rows.put(used, start + i, Tag::Words, if i == 0 { parent } else { rows.id(start) }, fields);
    }
}

fn quota(store: &Store, permit: WatchPermit) -> &Quota {
    if permit.bank == HISTORY { &store.history[permit.example as usize] }
    else { &store.detail[permit.first_page()] }
}

fn matching_child(active: Option<WatchPermit>, parent: WatchHandle, example: Example, object: Object, tag: Tag) -> bool {
    active == Some(parent.permit) && example == parent.permit.example && object == parent.permit.object
        && child_tag(parent.permit, tag)
}

fn emit_child_inner(parent: WatchHandle, example: Example, object: Object, tag: Tag, fields: [u64; 8],
    definition: Option<(u64, &[u64])>) -> Option<WatchHandle>
{
    let store = WATCHES.get()?;
    let permit = parent.permit;
    let quota = quota(store, permit);
    quota.stats.seen.fetch_add(1, Relaxed);
    let mut state = quota.claim()?;
    if !matching_child(state.permit, parent, example, object, tag) || !permit.is_current(store.boot_epoch)
    {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return None;
    }
    let count = definition.map_or(1, |(_, words)| words.len().div_ceil(5));
    if count == 0 || count > permit.capacity() - state.used {
        quota.stats.required_drop.fetch_add(1, Relaxed);
        if definition.is_some() {
            quota.stats.incomplete.fetch_add(1, Relaxed);
        }
        return None;
    }
    let Some(rows) = Rows::reserve(store, permit, count) else {
        quota.stats.required_drop.fetch_add(1, Relaxed);
        if definition.is_some() {
            quota.stats.incomplete.fetch_add(1, Relaxed);
        }
        return None;
    };
    if let Some((kind, words)) = definition {
        put_definition(&rows, state.used, 0, parent.row, kind, words);
    } else {
        rows.put(state.used, 0, tag, parent.row, fields);
    }
    state.used += count;
    quota.committed.store(state.used, Release);
    Some(WatchHandle { permit, row: rows.id(0), tag })
}

pub(crate) fn emit_child(parent: WatchHandle, example: Example, object_id: u64, generation: u64, tag: Tag,
    fields: [u64; 8]) -> Option<WatchHandle>
{
    if tag == Tag::Words { return None; }
    emit_child_inner(parent, example, Object { id: object_id, generation }, tag, fields, None)
}

pub(crate) fn emit_definition(parent: WatchHandle, example: Example, object_id: u64, generation: u64, kind: u64,
    words: &[u64]) -> Option<WatchHandle>
{
    emit_child_inner(parent, example, Object { id: object_id, generation }, Tag::Words, [U; 8], Some((kind, words)))
}

fn select(store: &Store, bank: usize, slice: usize, example: Example, object: Object,
    continuity: u32, bank_epoch: u32) -> Option<WatchPermit>
{
    if continuity == 0 || bank_epoch == 0 || (bank == HISTORY && example as usize >= HISTORY_EXAMPLES)
        || (bank == DETAIL && slice >= super::CAPTURE_SLICES)
    {
        return None;
    }
    let chain_id = store.chain.fetch_add(1, Relaxed);
    Some(WatchPermit { boot_epoch: store.boot_epoch, bank_epoch, continuity, bank, slice, example, object, chain_id })
}

// Requires the selected history capability and the same consumed identity. A proven submission
// supplies the original slice, so a delayed worker never selects its current flip.
pub(crate) fn begin_detail(history: WatchHandle, slice: usize, bank_epoch: u32, example: Example,
    object_id: u64, generation: u64, tag: Tag, fields: [u64; 8]) -> Option<WatchHandle>
{
    if DETAIL_RECORD.load(Relaxed) != bank_epoch || bank_epoch == 0 { return None; }
    let store = WATCHES.get()?;
    let source = history.permit;
    let object = Object { id: object_id, generation };
    if source.bank != HISTORY || history.tag != Tag::Publish || source.object != object
        || !source.is_current(store.boot_epoch)
    {
        return None;
    }
    if source.example == Example::Static {
        let entry = store.meshes.find(object_id, false)?;
        let mesh = entry.claim()?;
        if entry.tainted.load(Acquire) || mesh.ready.and_then(|ready| ready.watch) != Some(history) {
            return None;
        }
    }
    if example != source.example && !(source.example == Example::MaterialFirst && example == Example::MaterialSecond) {
        return None;
    }
    let permit = select(store, DETAIL, slice, example, object, source.continuity, bank_epoch)?;
    let quota = quota(store, permit);
    quota.stats.seen.fetch_add(1, Relaxed);
    begin_watch_root(store, quota, permit, tag, fields, None)
}

fn read<const N: usize>(base: u64, offset: u64) -> Option<[u8; N]> {
    use windows_sys::Win32::System::{Diagnostics::Debug::ReadProcessMemory, Threading::GetCurrentProcess};
    let addr = base.checked_add(offset)?;
    if !crate::gpu::cp::valid(addr, N as u64)
        || crate::hosted::armed(addr) || crate::hosted::armed(addr.checked_add(N as u64)?.checked_sub(1)?)
    {
        return None;
    }
    let mut bytes = [0; N];
    let mut got = 0;
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), addr as _, bytes.as_mut_ptr().cast(), N, &mut got) };
    (ok != 0 && got == N).then_some(bytes)
}

fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}

fn read_word(base: u64, offset: u64) -> Option<u64> {
    read(base, offset).map(u64::from_le_bytes)
}

fn history_store() -> Option<(&'static Store, u32)> {
    if !super::history(group::HISTORY) { return None; }
    let interval = history_epoch();
    if interval == 0 { return None; }
    Some((WATCHES.get()?, interval))
}

fn factory_actor() -> Option<(u64, u64)> {
    let stack = crate::hle::libs::fiber::observe_stack(false);
    if stack.fiber == 0 {
        return crate::thread::current().map(|thread| (0, thread.id));
    }
    (stack.generation != U).then_some((stack.fiber, stack.generation))
}

pub(crate) extern "sysv64" fn mesh_factory_enter(regs: *const u64, _: u32) {
    let Some((store, interval)) = history_store() else { return };
    let (saved_rsp, slot, input) = unsafe { (*regs.add(4), *regs.add(6), *regs.add(7)) };
    let Some(entry_rsp) = super::upper::site_rsp(saved_rsp) else { return };
    let Some(actor) = factory_actor() else {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    };
    let Some(bytes) = super::upper::read::<16>(input, 0) else {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    };
    let (wrapper, stream) = (word(&bytes), word(&bytes[8..]));
    if wrapper == 0 || stream == 0 || slot == 0 { return; }
    let Some(entry) = store.factory.find(entry_rsp, true) else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    let Some(mut seen) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    entry.tainted.store(false, Release);
    *seen = Factory { interval, start: now(), wrapper, stream, slot, entry_rsp, actor, ..Factory::default() };
    store.life.input.fetch_add(1, Relaxed);
}

pub(crate) extern "sysv64" fn mesh_factory_output(regs: *const u64, _: u32) {
    let Some((store, interval)) = history_store() else { return };
    let (slot, frame, payload) = unsafe { (*regs, *regs.add(5), *regs.add(12)) };
    let Some(entry_rsp) = frame.checked_add(8) else { return };
    let Some(entry) = store.factory.find(entry_rsp, false) else {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    };
    let Some(mut seen) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    let mut factory = std::mem::take(&mut *seen);
    if entry.tainted.load(Acquire) || factory.interval != interval || factory.entry_rsp != entry_rsp
        || factory.slot != slot || payload == 0 || factory_actor() != Some(factory.actor)
    {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    }
    factory.payload = payload;
    factory.output_tick = now();
    drop(seen);
    let Some(entry) = store.meshes.find(factory.wrapper, true) else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    let Some(mut mesh) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    if mesh.ready.is_some_and(|ready| ready.factory.interval != interval) {
        mesh.ready = None;
    }
    if mesh.candidate.is_some_and(|old| old.interval == interval) {
        entry.tainted.store(true, Release);
        store.life.missing.fetch_add(1, Relaxed);
        return;
    }
    mesh.candidate = Some(factory);
    store.life.output.fetch_add(1, Relaxed);
}

pub(crate) extern "sysv64" fn mesh_published(regs: *const u64, _: u32) {
    let Some((store, interval)) = history_store() else { return };
    let (wrapper, proposed) = unsafe { (*regs.add(3), *regs.add(14)) };
    let Some(entry) = store.meshes.find(wrapper, false) else { return };
    let Some(mut mesh) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    let prior = mesh.ready.take();
    if let Some(previous) = prior.filter(|previous| previous.factory.interval == interval) {
        store.life.invalidated.fetch_add(1, Relaxed);
        if !entry.tainted.load(Acquire) {
            record_invalidation(previous, now(), 1);
        }
    }
    let Some(factory) = mesh.candidate.take() else { return };
    if entry.tainted.load(Acquire) || factory.interval != interval || factory.payload != proposed {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    }
    let map = crate::mem::MAP_GEN.load(Acquire);
    let values = read_word(wrapper, 0x20).zip(read::<5>(wrapper, 0x68));
    let Some((payload, fields)) = values else {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    };
    if payload == 0 || payload != factory.payload || fields[4] != 0x0b
        || entry.tainted.load(Acquire) || map != crate::mem::MAP_GEN.load(Acquire)
        || interval != history_epoch()
    {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    }
    if mesh.reused {
        store.life.reuse.fetch_add(1, Relaxed);
    }
    let generation = store.generation.fetch_add(1, Relaxed);
    mesh.reused = true;
    mesh.ready = Some(Ready { factory, object: Object { id: wrapper, generation }, tick: now(), first_use: None, state: fields[4],
        error: u32::from_le_bytes(fields[..4].try_into().unwrap()), watch: None });
    store.life.published.fetch_add(1, Relaxed);
}

fn record_invalidation(ready: Ready, tick: u64, reason: u64) {
    if let Some(parent) = ready.watch {
        emit_child(parent, Example::Static, ready.object.id, ready.object.generation, Tag::Lifetime, [
            MESH_INVALIDATED, ready.object.id, ready.object.generation, ready.factory.payload, tick, reason, U, U,
        ]);
    }
}

pub(crate) extern "sysv64" fn mesh_invalidated(regs: *const u64, _: u32) {
    let Some((store, interval)) = history_store() else { return };
    let (wrapper, prior) = unsafe { (*regs.add(6), *regs.add(14)) };
    let Some(entry) = store.meshes.find(wrapper, false) else { return };
    let Some(mut mesh) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    if let Some(ready) = mesh.ready.filter(|ready| ready.factory.interval == interval
        && ready.factory.payload == prior)
    {
        mesh.ready = None;
        store.life.invalidated.fetch_add(1, Relaxed);
        if !entry.tainted.load(Acquire) {
            record_invalidation(ready, now(), 0);
        }
    }
}

pub(crate) extern "sysv64" fn mesh_static_use(regs: *const u64, _: u32) {
    let Some((store, interval)) = history_store() else { return };
    // The callback receives saved registers immediately above saved RFLAGS.
    let (wrapper, selection, flags) = unsafe { (*regs.add(1), *regs, *regs.sub(1)) };
    let quota = &store.history[Example::Static as usize];
    quota.stats.seen.fetch_add(1, Relaxed);
    let Some(entry) = store.meshes.find(wrapper, false) else {
        store.life.missing.fetch_add(1, Relaxed);
        return;
    };
    let Some(mut mesh) = entry.claim() else {
        store.life.busy_or_full.fetch_add(1, Relaxed);
        return;
    };
    let Some(ready) = mesh.ready.as_mut().filter(|ready| ready.factory.interval == interval) else {
        store.life.before_ready.fetch_add(1, Relaxed);
        return;
    };
    if entry.tainted.load(Acquire) {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return;
    }
    let first_use = *ready.first_use.get_or_insert_with(|| {
        store.life.first_use.fetch_add(1, Relaxed);
        now()
    });
    if quota.committed.load(Acquire) != 0 || ready.watch.is_some() {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return;
    }
    let map = crate::mem::MAP_GEN.load(Acquire);
    let Some(payload) = read_word(wrapper, 0x20).filter(|&p| p == ready.factory.payload) else {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        return;
    };
    // The branch after the payload and geometry loads chooses alternate indices on bit 1.
    if flags & (1 << 6) == 0 {
        quota.stats.counted_only.fetch_add(1, Relaxed);
        return;
    }
    let Some(geometry) = read_word(payload, 0x70).filter(|&p| p != 0) else {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        return;
    };
    let Some(descriptors) = read_word(geometry, 0x290).filter(|&p| p != 0) else {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        return;
    };
    let Some(bytes) = read::<176>(descriptors, 0) else {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        return;
    };
    if entry.tainted.load(Acquire) || map != crate::mem::MAP_GEN.load(Acquire)
        || read_word(wrapper, 0x20) != Some(payload) || interval != history_epoch()
    {
        quota.stats.incomplete.fetch_add(1, Relaxed);
        return;
    }
    let use_tick = now();
    let mut def = [0; 34];
    def[..12].copy_from_slice(&[ready.factory.start, ready.factory.output_tick, ready.tick, first_use, use_tick,
        ready.factory.stream, ready.factory.slot, geometry, descriptors, map, MESH_FIRST_USE, selection]);
    for (i, bytes) in bytes.chunks_exact(8).enumerate() {
        def[12 + i] = word(bytes);
    }
    let Some(permit) = select(store, HISTORY, 0, Example::Static, ready.object, interval, interval) else { return };
    let fields = [MESH_READY, wrapper, ready.object.generation, payload, ready.tick,
        u64::from(ready.state), u64::from(ready.error), use_tick];
    ready.watch = begin_watch_root(store, quota, permit, Tag::Publish, fields, Some((MESH_STREAMS, &def)));
}

pub(crate) fn mesh_watch(wrapper: u64, payload: u64, generation: u64) -> Option<WatchHandle> {
    let (store, interval) = history_store()?;
    let entry = store.meshes.find(wrapper, false)?;
    let mesh = entry.claim()?;
    let ready = mesh.ready?;
    (!entry.tainted.load(Acquire) && ready.factory.interval == interval
        && ready.factory.payload == payload && ready.object.generation == generation).then_some(ready.watch).flatten()
}

pub(super) const SLOT_FIELDS: usize = 12;

pub(super) fn required_slots_retained(slots: &[[u64; SLOT_FIELDS]]) -> bool {
    let retained = |bank: usize, example: usize| {
        slots.iter().any(|r| r[0] == bank as u64 && r[2] == example as u64 && r[7] == 1 && r[8] == 0)
    };
    (0..HISTORY_EXAMPLES).all(|example| retained(HISTORY, example))
        && (0..=Example::MaterialSecond as usize).all(|example| retained(DETAIL, example))
}

pub(super) struct Snapshot {
    pub(super) details: Vec<Row>,
    pub(super) history: Vec<Row>,
    pub(super) slots: Vec<[u64; SLOT_FIELDS]>,
    pub(super) lifecycle: [u64; 9],
}

pub(super) fn bytes() -> usize {
    WATCHES.get().map_or(0, |_| std::mem::size_of::<Store>()
        + CANDIDATES * (std::mem::size_of::<Keyed<Factory>>() + std::mem::size_of::<Keyed<Mesh>>()))
}

pub(super) fn snapshot(epoch: u32, cutoff: u64) -> Option<Snapshot> {
    let store = WATCHES.get()?;
    let storage = STORAGE.get()?;
    let life = &store.life;
    let mut snapshot = Snapshot {
        details: Vec::new(), history: Vec::new(), slots: Vec::with_capacity(DETAIL_SLOTS + HISTORY_EXAMPLES),
        lifecycle: [&life.input, &life.output, &life.published, &life.first_use, &life.invalidated, &life.reuse,
            &life.before_ready, &life.missing, &life.busy_or_full].map(|n| n.load(Relaxed)),
    };
    for (bank, quotas, rows) in [
        (DETAIL, store.detail.as_slice(), &mut snapshot.details),
        (HISTORY, store.history.as_slice(), &mut snapshot.history),
    ] {
        for (i, quota) in quotas.iter().enumerate() {
            let committed = quota.committed.load(Acquire);
            let first_page = if bank == HISTORY { HISTORY_PAGES_PER_EXAMPLE * i } else { i };
            let prior = rows.len();
            for j in 0..committed {
                let page = &storage.banks[bank].pages[first_page + j / PAGE_ROWS];
                // Committed rows remain immutable through the control-thread dump.
                let row = unsafe { *(*page.rows[j % PAGE_ROWS].get()).assume_init_ref() };
                if row.tick <= cutoff && (bank == HISTORY || row.epoch == epoch) {
                    rows.push(row);
                }
            }
            let retained = rows.len() - prior;
            let slice = if bank == HISTORY { 0 } else { i / super::EXAMPLES_PER_SLICE };
            let capacity = if bank == HISTORY { HISTORY_PAGES_PER_EXAMPLE * PAGE_ROWS } else { PAGE_ROWS };
            // bank, slice, example, quota, seen, counted only, selected, retained,
            // incomplete, required drop, rows, row high water.
            snapshot.slots.push([bank as u64, slice as u64, (i % super::EXAMPLES_PER_SLICE) as u64,
                capacity as u64, quota.stats.seen.load(Relaxed), quota.stats.counted_only.load(Relaxed),
                u64::from(committed != 0), u64::from(retained != 0), quota.stats.incomplete.load(Relaxed),
                quota.stats.required_drop.load(Relaxed), retained as u64, committed as u64]);
        }
    }
    Some(snapshot)
}

// Control thread only, after the existing quiescence check and successful dump.
pub(super) fn clear_detail() {
    let Some(store) = WATCHES.get() else { return };
    for slot in &store.detail {
        if let Some(mut state) = slot.state.claim() {
            *state = QuotaState::default();
            slot.committed.store(0, Relaxed);
            slot.stats.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permit() -> WatchPermit {
        WatchPermit {
            boot_epoch: 1, bank_epoch: 2, continuity: 3, bank: DETAIL, slice: 2,
            example: Example::Static, object: Object { id: 9, generation: 11 }, chain_id: 17,
        }
    }

    #[test]
    fn child_requires_original_example_generation_and_chain() {
        let permit = permit();
        let parent = WatchHandle { permit, row: 23, tag: Tag::Root };
        assert!(matching_child(Some(permit), parent, Example::Static, permit.object, Tag::Packet));
        assert!(!matching_child(Some(permit), parent, Example::LateLod, permit.object, Tag::Packet));
        assert!(!matching_child(Some(permit), parent, Example::Static,
            Object { generation: permit.object.generation + 1, ..permit.object }, Tag::Packet));
        assert!(!matching_child(Some(WatchPermit { chain_id: 18, ..permit }), parent,
            Example::Static, permit.object, Tag::Packet));
    }

    #[test]
    fn required_material_evidence_includes_the_second_pass() {
        let retained = |bank: usize, example: usize| {
            let mut row = [0; SLOT_FIELDS];
            row[0] = bank as u64;
            row[2] = example as u64;
            row[7] = 1;
            row
        };
        let mut rows = (0..HISTORY_EXAMPLES).flat_map(|i| [retained(DETAIL, i), retained(HISTORY, i)]).collect::<Vec<_>>();
        assert!(!required_slots_retained(&rows));
        rows.push(retained(DETAIL, Example::MaterialSecond as usize));
        assert!(required_slots_retained(&rows));
        rows.last_mut().unwrap()[8] = 1;
        assert!(!required_slots_retained(&rows));
    }

    #[test]
    fn examples_have_disjoint_physical_quotas() {
        let permit = permit();
        assert_eq!(permit.first_page(), 16);
        assert_eq!(permit.capacity(), 1024);
        assert_eq!(WatchPermit { example: Example::Skin, ..permit }.first_page(), 18);
        let history = WatchPermit { bank: HISTORY, example: Example::Skin, ..permit };
        assert_eq!(history.first_page(), 8);
        assert_eq!(history.capacity(), 4096);
    }
}
