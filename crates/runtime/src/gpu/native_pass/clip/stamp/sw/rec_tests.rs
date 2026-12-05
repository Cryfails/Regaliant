//! SW reads the shared depth-pass record. Each test builds the record directly through the record's
//! own builder. That builder is armed only by the startup hook gate, so every test runs itself again
//! in a child process that starts with the gate on.

use super::*;
use crate::gpu::native_pass::direct::span::consumed::{Storage, Words};
use crate::gpu::native_pass::packet::spot::{
    self, ClearCapture, ClearOutcome, Identity, PairSlice, SpotPassCapture, ViewportBranch, ViewportWrite,
};
use crate::hle::libs::agc::pm4_hdr;

const E: u64 = 41;
const CLOSED: u32 = 0x0400_0000;
const GFX: u32 = crate::gpu::GFX;
const PRODUCER: u64 = 7;
const STREAM: Storage = Storage { allocation: 1, generation: 9, mapping: 4, version: 7 };
const DATA: Storage = Storage { allocation: 2, ..STREAM };
const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];

thread_local! {
    static VETO_FIRST: Cell<bool> = const { Cell::new(false) };
    /// Added to the invocation the record's emits carry, so the record disagrees with the title's journal.
    static SKEW: Cell<u64> = const { Cell::new(0) };
}

fn put32(at: u64, value: u32) { unsafe { (at as *mut u32).write_unaligned(value) } }
fn put64(at: u64, value: u64) { unsafe { (at as *mut u64).write_unaligned(value) } }
fn get32(at: u64) -> u32 { unsafe { (at as *const u32).read_unaligned() } }

fn in_hooks_process(test: &str) -> bool {
    const CHILD: &str = "NPASS_SW_RECORD_FIXTURE";
    if std::env::var(CHILD).as_deref() == Ok(test) { return true; }
    let module = module_path!().split_once("::").unwrap().1;
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &format!("{module}::{test}"), "--nocapture"]).env(CHILD, test)
        .env("DS_NATIVE_PASS_HOOKS", "1").env("DS_NATIVE_PASS", "0").output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success() && stdout.contains("running 1 test"), "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr));
    false
}

struct Rig {
    base: u64,
    tables: Cell<u64>,
}

fn rig(test: impl FnOnce(&Rig)) {
    crate::mem::np12_unarmed_fixture(|base, _| {
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 0x10000); }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                set_test_seeds(&[]);
                legacy_fixture(false);
                fixture::occurrence(false);
                ue::submit::edge_seam(false);
                fixture::SUBMISSION.set(1);
                title_job(None);
                SKEW.set(0);
            }
        }
        let _reset = Reset;
        legacy_fixture(false);
        fixture::occurrence(true);
        ue::submit::edge_seam(true);
        // The title's job: the game fiber generation every command buffer of this rig is built by.
        title_job(Some(PRODUCER));
        set_test_seeds(&[]);
        let data = base + 0xc000;
        put64(data, base + 0xc100);
        put64(data + 8, base + 0xcf00);
        put64(data + 24, base + 0xc100);
        arm(E, true);
        reach::install_all_zero();
        test(&Rig { base, tables: Cell::new(base + 0xc100) });
        reach::install(None);
        stop();
    });
}

struct Cb {
    cb: u64,
    begin: u64,
    end: u64,
    encoder: u64,
    id: u64,
    /// The fiber generation of the job that built this command buffer (0: none).
    job: u64,
}

struct Block {
    packet: u64,
    table: u64,
    n: u32,
}

impl Rig {
    fn cb(&self, k: u64) -> Cb {
        let cb = self.base + 0x1000 + k * 0x300;
        let begin = self.base + 0x4000 + k * 0x400;
        let end = begin + 0x400;
        let encoder = self.base + 0x8000 + k * 0x100;
        for (at, value) in [(cb, begin), (cb + 8, end), (cb + 16, begin), (cb + 24, end), (cb + 0x200, self.base + 0xc000), (encoder, cb)] {
            put64(at, value);
        }
        construct(E, cb, begin, end);
        let table = TABLE.get().unwrap();
        let id = table.slots[table.probe(cb).unwrap()].generation.load(Relaxed);
        Cb { cb, begin, end, encoder, id, job: TITLE_JOB.get().unwrap_or(0) }
    }
}

impl Cb {
    fn cursor(&self) -> u64 { u64::from(get32(self.cb + 16)) | u64::from(get32(self.cb + 20)) << 32 }
    fn entry(&self) -> (u64, u32) { (self.begin, ((self.cursor() - self.begin) / 4) as u32) }
    fn span(&self) -> Range<u64> { self.begin..self.cursor() }

    fn key(&self) -> Construction { Construction { epoch: E, cb: self.cb, id: self.id, begin: self.begin, end: self.end } }

    fn raw(&self, words: &[u32]) -> u64 {
        let at = self.cursor();
        for (i, &word) in words.iter().enumerate() { put32(at + i as u64 * 4, word); }
        put64(self.cb + 16, at + words.len() as u64 * 4);
        at
    }

    /// A packet the title wrote through an HLE function: written and emitted.
    fn hle(&self, words: &[u32]) -> u64 {
        let pin = begin_emit(E, self.cb);
        let at = self.raw(words);
        finish_emit(pin, E, self.cb, at, words);
        at
    }

    fn draw(&self) -> u64 { self.hle(&DRAW) }
    fn set(&self, word: u32) -> u64 { self.hle(&[pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, word]) }
    fn op(&self, operation: u32) -> u64 { self.hle(&[pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, operation]) }
    fn clear_state(&self) -> u64 { self.hle(&[pm4_hdr(op::CLEAR_STATE, 1, false), 0]) }

    fn block(&self, rig: &Rig) -> Block {
        let table = rig.tables.get();
        rig.tables.set(table + 0x80);
        let packet = self.hle(&[pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, 0]);
        put64(self.cb + 0x218, packet);
        put64(self.cb + 0x220, table);
        Block { packet, table, n: 0 }
    }

    /// The title appends a pair: the helper stores the pair and the count (the title's patch writer journals it),
    /// and the hook site is its return address, so a hooked pair fires the hook after both stores.
    fn pair(&self, block: &mut Block, register: u32, word: u32, hooked: bool) {
        put32(block.table + u64::from(block.n) * 8, register);
        put32(block.table + u64::from(block.n) * 8 + 4, word);
        put32(block.packet + 12, block.n + 1);
        patch_header(E, block.packet, PatchField::Count, [block.n + 1, 0]);
        if hooked {
            put32(self.encoder + 0xfc, word);
            put32(self.cb + 0x218 + 0x24, 16 - (block.n + 1));
            put32(self.cb + 0x218 + 0x34, 16);
            hook(E, crate::gpu::native_pass::clip::RESET, self.encoder);
        }
        block.n += 1;
    }

    /// The setup block every recorded pass opens with: the six viewport pairs.
    fn open(&self, rig: &Rig) -> Block {
        let mut block = self.block(rig);
        for i in 0..6 { self.pair(&mut block, 0x10f + i, 20 + i, false); }
        block
    }

    fn jump(&self, child: &Cb, chain: bool) -> u64 {
        let words = ((child.cursor() - child.begin) / 4) as u32;
        self.hle(&[pm4_hdr(op::INDIRECT_BUFFER, 3, false), child.begin as u32, (child.begin >> 32) as u32,
            words | u32::from(chain) << 20 | 1 << 23])
    }
}

fn construction(cb: &Cb) -> dp::Construction {
    dp::Construction { object: cb.cb, id: cb.id, stamp_generation: cb.id, route_generation: 3, producer: cb.job }
}

fn accepted(entry: u32) -> dp::Accepted { dp::Accepted { epoch: E, queue: GFX, submission: fixture::SUBMISSION.get(), entry } }

fn slot(cb: u64) -> &'static Slot {
    let table = TABLE.get().unwrap();
    &table.slots[table.probe(cb).unwrap()]
}

fn words_at(from: u64, to: u64) -> Vec<u32> { (from..to).step_by(4).map(get32).collect() }

/// The author the title's own journal gives the packet of `len` words at `address`.
fn store_at(cb: &Cb, address: u64, len: usize) -> Store {
    let receipt = emit_receipt(E, cb.cb, cb.id, address, &words_at(address, address + 4 * len as u64)).unwrap();
    Store { producer: Producer(receipt.producer), invocation: receipt.invocation }
}

/// The author the title's journal gives the completed hook of pair `index` of `block`.
fn hook_store(cb: &Cb, block: &Block, index: u32) -> Store {
    let facts = setter_receipt(E, cb.cb, cb.id, block.packet, index).unwrap();
    Store { producer: Producer(facts.producer), invocation: facts.invocation }
}

fn pair_of(cb: &Cb, index: usize) -> Pair { super::record(slot(cb.cb), E).unwrap().journal.lock().pairs[index] }

fn lifetime_of(cb: &Cb, accepted: dp::Accepted, storage: usize) -> dp::Lifetime {
    dp::Lifetime { construction: construction(cb), bounds: cb.begin..cb.end, cursor: cb.cursor(), accepted: cb.begin..cb.cursor(),
        first_use: accepted, lifecycle: Box::new([dp::Lifecycle::Construct]), producer_history: Ok(()), storage }
}

fn capture(root: &Cb, table: u64) -> Arc<SpotPassCapture> {
    let id = Identity { epoch: E, producer: root.job, encoder: root.encoder, cb: root.cb, mapping: STREAM.mapping,
        generation: Some(spot::Generation::Ordered(3)), bind_serial: 10 };
    let pairs: [[u32; 2]; 6] = std::array::from_fn(|i| [0x10f + i as u32, 20 + i as u32]);
    let slice = Arc::new(PairSlice { caller: 0x911f3c, source: 0x7000, block: root.begin, data_cb: 0x6000,
        data_bounds: [table, table + 48, table], arena: table, table_at_append: table,
        header_at_append: [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), table as u32, (table >> 32) as u32, 6],
        capacity: 6, remaining: 0, front_cursor: root.begin + 16, first_pair: 0, position: table, pairs: Box::new(pairs) });
    let viewport = Arc::new(ViewportWrite { identity: id, words: pairs.map(|pair| pair[1]), slice });
    Arc::new(SpotPassCapture {
        identity: id, set: Some([0; 80]), bind: Default::default(), stencil_address: None, targets: None, depth: None,
        colours: Default::default(), viewport: Some(ViewportBranch::Emitted(Some(viewport))),
        clear: ClearCapture { fills: Vec::new(), outcome: Some(ClearOutcome::NoOp), ..Default::default() },
        calls: Vec::new(), optional_drawer_taken: Some(false), raster: None, fade_return: Some(0xa130c1), refusals: Vec::new(), view: 0,
    })
}

struct Exec<'a> {
    b: dp::Builder,
    cbs: &'a [&'a Cb],
    entry: u32,
    chain: bool,
    first_block: bool,
}

impl Exec<'_> {
    fn run(&mut self, index: usize) {
        let cb = self.cbs[index];
        let construction = construction(cb);
        let words = words_at(cb.begin, cb.cursor());
        let mut draws = 0u32;
        let mut i = 0;
        while i < words.len() {
            let header = words[i];
            let len = if header == 0x8000_0000 { 1 } else { ((header >> 16) & 0x3fff) as usize + 2 };
            let packet = &words[i..i + len];
            let address = cb.begin + 4 * i as u64;
            // The record's author facts are the title's own journal, through the feed's two receipts.
            let owned = emit_receipt(E, cb.cb, cb.id, address, packet)
                .unwrap_or_else(|reason| panic!("emit receipt at {address:#x}: {reason:?}"));
            let mut emit = owned.emit(construction);
            emit.invocation += SKEW.get();
            let at = self.b.fetch(address, packet, Some(emit)).unwrap();
            match (header >> 8) & 0xff {
                op::LOAD_CONTEXT_REG_INDEX => {
                    let table = u64::from(packet[1]) | u64::from(packet[2]) << 32;
                    let count = packet[3];
                    self.b.pair_window(at, dp::PairWindow { data_bounds: table..table + 8 * u64::from(count),
                        opened_before_setup: false, scope: dp::PairScope::Pass, storage: 1, committed_count: count }).unwrap();
                    for k in 0..count {
                        let pair = [get32(table + 8 * u64::from(k)), get32(table + 8 * u64::from(k) + 4)];
                        let receipt = (pair[0] == 0x204).then(|| {
                            let facts = setter_receipt(E, cb.cb, cb.id, address, k).expect("a completed hook");
                            dp::SetterReceipt { at, producer: facts.producer, construction, encoder: facts.encoder,
                                encoder_cb: facts.encoder_cb, invocation: facts.invocation, site: facts.site, table: DATA,
                                index: k, pair_address: facts.pair_address, committed_pair: facts.committed_pair,
                                count_address: facts.count_address, committed_count: facts.committed_count,
                                cached_address: facts.cached_address, cached_word: facts.cached_word }
                        });
                        self.b.pair(at, k, pair, receipt).unwrap();
                    }
                    if std::mem::take(&mut self.first_block) { self.b.bind_viewport().unwrap(); }
                }
                op::DRAW_INDEX_AUTO => {
                    let key = DrawKey { packet: at.packet, sequence: fixture::SUBMISSION.get(), entry: self.entry, ordinal: draws, depth: at.depth,
                        callers: at.callers };
                    // A test can have the first draw's own writes refused: every later draw then carries that veto.
                    let writes = if draws == 0 && VETO_FIRST.get() { Err(dp::Refusal::ShaderWrites) } else { Ok(Vec::new()) };
                    self.b.use_draw(at, key, 1, writes).unwrap();
                    draws += 1;
                }
                op::INDIRECT_BUFFER => {
                    let target = u64::from(packet[1]) | u64::from(packet[2]) << 32;
                    let child = self.cbs.iter().position(|c| c.begin == target).unwrap();
                    self.b.child(at, child).unwrap();
                    self.run(child);
                    self.b.child_end().unwrap();
                    if self.chain { break; }
                }
                _ => {}
            }
            i += len;
        }
    }
}

/// The record of the pass over `cbs[0]`, its indirect buffers after it, executed as the title wrote them.
fn build_with(rig: &Rig, cbs: &[&Cb], entry: u32, chain: bool, edit: impl FnOnce(&mut dp::Input)) -> Arc<dp::Record> {
    let root = cbs[0];
    let accepted = accepted(entry);
    let first_table = rig.base + 0xc100;
    let tables = words_at(first_table, rig.tables.get());
    let mut protected = vec![Words::immutable(STREAM, root.begin, words_at(root.begin, root.cursor()).into()).unwrap(),
        Words::immutable(DATA, first_table, tables.into()).unwrap()];
    let mut lifetimes = vec![lifetime_of(root, accepted, 0)];
    for (k, cb) in cbs.iter().enumerate().skip(1) {
        let backing = Storage { allocation: 3 + k as u64, ..STREAM };
        protected.push(Words::immutable(backing, cb.begin, words_at(cb.begin, cb.cursor()).into()).unwrap());
        lifetimes.push(lifetime_of(cb, accepted, protected.len() - 1));
    }
    let mut input = dp::Input { accepted, lifetimes, protected, prior_writes: Ok(Vec::new()), handover: None,
        root_window: root.begin..root.cursor(), root_draw_ordinal: 0, setup_cursor: root.begin };
    edit(&mut input);
    let capture = capture(root, u64::from(get32(root.begin + 4)) | u64::from(get32(root.begin + 8)) << 32);
    let builder = dp::arm(true, || Ok(capture), || Ok(input)).unwrap().expect("hook gate on");
    let mut exec = Exec { b: builder, cbs, entry, chain, first_block: true };
    exec.run(0);
    Arc::new(exec.b.finish().unwrap_or_else(|suffix| panic!("record refused: {suffix:?}")))
}

fn build(rig: &Rig, cbs: &[&Cb]) -> Arc<dp::Record> { build_with(rig, cbs, 0, false, |_| {}) }

fn budgeted<T>(call: impl FnOnce() -> T) -> T {
    let mut budget = Budget::new(E);
    with_budget(&mut budget, call)
}

fn fold(entries: &[(u64, u32)]) -> Vec<Resolved> { apply_entries(1, &prepare(GFX, entries)) }

fn cell(resolved: &[Resolved], ordinal: usize, span: Range<u64>) -> StampCell {
    let cell = StampCell::default();
    cell.set(walk_stamp(&resolved[ordinal], &span, reach::pin()));
    cell
}

fn row(name: &str) -> Option<u64> {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.split_whitespace().find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
}

/// The title's pass: setup block, one clip word, one draw.
fn simple(rig: &Rig, k: u64, word: u32) -> (Cb, u64) {
    let cb = rig.cb(k);
    cb.open(rig);
    cb.set(word);
    let draw = cb.draw();
    (cb, draw)
}

fn at(cb: &Cb, draw: u64) -> Result<u8, StampRefusal> {
    cell(&fold(&[cb.entry()]), 0, cb.span()).at(draw)
}

#[test]
fn rec_end_to_end_credits_the_recorded_clip() {
    if !in_hooks_process("rec_end_to_end_credits_the_recorded_clip") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        assert_eq!(at(&cb, draw), Ok(1));
    });
}

#[test]
fn rec_lifetime_binds_the_recorded_construction() {
    if !in_hooks_process("rec_lifetime_binds_the_recorded_construction") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        let span = cb.span();
        assert_eq!(budgeted(|| lifetime(Some(&record), cb.key(), &span, None)), Ok(0));
        // A repeat names another acceptance than the first use.
        let repeat = Occurrence { id: OccurrenceId { submission: 2, entry: 0 }, predecessor: None, game: None };
        assert_eq!(budgeted(|| lifetime(Some(&record), cb.key(), &span, Some(repeat))), Err(StampRefusal::Resubmitted));
        // A replaced backing or another generation is not this lifetime.
        let moved = Construction { end: cb.end + 4, ..cb.key() };
        assert_eq!(budgeted(|| lifetime(Some(&record), moved, &span, None)), Err(StampRefusal::Grown));
        let other = Construction { id: cb.id + 1000, ..cb.key() };
        assert_eq!(budgeted(|| lifetime(Some(&record), other, &span, None)), Err(StampRefusal::UnmappedEntry));
        // Grow, reset and retire events in the recorded history replace the generation.
        let grown = build_with(rig, &[&cb], 0, false, |input| {
            input.lifetimes[0].lifecycle = Box::new([dp::Lifecycle::Construct, dp::Lifecycle::Grow]);
        });
        assert_eq!(budgeted(|| lifetime(Some(&grown), cb.key(), &span, None)), Err(StampRefusal::Grown));
        // A later construction of the same buffer replaces the generation after the record was published.
        publish_pass(record).unwrap();
        publish_lifecycle(E, cb.cb, cb.id + 1, cb.begin..cb.end);
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Refused(StampRefusal::Grown)));
    });
}

#[test]
fn rec_title_primary_is_the_recorded_producer() {
    if !in_hooks_process("rec_title_primary_is_the_recorded_producer") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        let generation = super::record(slot(cb.cb), E).unwrap();
        assert_eq!(generation.primary, Some(Producer(PRODUCER)));
        // The record's producer and the title's own capture of the construction name the same producer.
        assert_eq!(title_primary(Some(&record), &generation), Some(Producer(PRODUCER)));
        // Another generation of the record is not this construction.
        let other = Generation::new(Construction { id: cb.id + 1000, ..cb.key() });
        assert_eq!(title_primary(Some(&record), &other), None);
    });
}

#[test]
fn rec_title_emit_matches_the_executed_packet_once() {
    if !in_hooks_process("rec_title_emit_matches_the_executed_packet_once") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        let set = cb.begin + 16;
        let words = [pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED];
        let region = budgeted(|| RegionIndex::new(&record, 0, Site::root(None, cb.id))).unwrap();
        let store = store_at(&cb, set, 3);
        assert_eq!(store.producer, Producer(PRODUCER));
        assert_eq!(title_emit(Some(&region), set, &words), Some(store));
        // Other words at the same position, or a position the pass never executed, have no author.
        assert_eq!(title_emit(Some(&region), set, &[words[0], 0x204, 0]), None);
        assert_eq!(title_emit(Some(&region), set + 4, &words), None);
        assert_eq!(title_emit(None, set, &words), None);
    });
}

#[test]
fn rec_hooks_settle_against_the_setter_receipts() {
    if !in_hooks_process("rec_hooks_settle_against_the_setter_receipts") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLOSED, true);
        let draw = cb.draw();
        let record = build(rig, &[&cb]);
        let generation = super::record(slot(cb.cb), E).unwrap();
        // The hook completed at the hook: the pair is journaled with its author before any record exists.
        assert_eq!(generation.journal.lock().pairs.len(), 1);
        let pair = pair_of(&cb, 0);
        let store = hook_store(&cb, &block, 6);
        assert_eq!(pair.store, store);
        // The fold compares the record's setter receipt with the title's own completed hook.
        assert_eq!(title_hook(Some(&record), cb.key(), &pair), Ok(store));
        assert_eq!(title_hook(None, cb.key(), &pair), Err(StampRefusal::SharedWriter));
        let elsewhere = Pair { hook: HookReceipt { pair: 3, ..pair.hook }, ..pair };
        assert_eq!(title_hook(Some(&record), cb.key(), &elsewhere), Err(StampRefusal::SharedWriter));
        let cached = Pair { hook: HookReceipt { word: 0, ..pair.hook }, ..pair };
        assert_eq!(title_hook(Some(&record), cb.key(), &cached), Err(StampRefusal::CachedWordDiffers));
        // Another job, encoder, site or invocation than the record's setter names is another hook.
        let job = Store { producer: Producer(PRODUCER + 1), ..pair.store };
        assert_eq!(title_hook(Some(&record), cb.key(), &Pair { store: job, ..pair }), Err(StampRefusal::SharedWriter));
        let invocation = Store { invocation: pair.store.invocation + 1, ..pair.store };
        assert_eq!(title_hook(Some(&record), cb.key(), &Pair { store: invocation, ..pair }), Err(StampRefusal::SharedWriter));
        assert_eq!(title_hook(Some(&record), cb.key(), &Pair { encoder: pair.encoder + 8, ..pair }), Err(StampRefusal::SharedWriter));
        assert_eq!(title_hook(Some(&record), cb.key(), &Pair { site: pair.site + 1, ..pair }), Err(StampRefusal::SharedWriter));
        publish_pass(record).unwrap();
        assert_eq!(at(&cb, draw), Ok(1));
    });
}

#[test]
fn rec_lease_covers_the_executed_storage() {
    if !in_hooks_process("rec_lease_covers_the_executed_storage") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLOSED, true);
        let set = cb.set(CLOSED);
        cb.draw();
        let record = build(rig, &[&cb]);
        let site = Site::root(None, cb.id);
        let region = budgeted(|| RegionIndex::new(&record, 0, site)).unwrap();
        let lease = construction_lease(cb.key(), Some(&region), &cb.span()).expect("a lease from the record");
        assert!(consumption_ready(site, &*lease));
        assert!(lease.validate().is_ok());
        let store = store_at(&cb, set, 3);
        assert!(lease.attributed(store, set, 3));
        assert!(!lease.attributed(Store { invocation: 1, ..store }, set, 3));
        assert!(!lease.attributed(Store { producer: Producer(PRODUCER + 1), ..store }, set, 3));
        assert_eq!(lease.pair_window(block.packet, block.table, 7), Some(block.table..block.table + 56));
        assert_eq!(lease.pair_window(block.packet, block.table + 8, 7), None);
        let setter = hook_store(&cb, &block, 6);
        assert!(lease.count_commit(block.packet + 12, 7, Some(setter)));
        assert!(!lease.count_commit(block.packet + 12, 6, Some(setter)));
        assert!(construction_lease(cb.key(), None, &cb.span()).is_none());
        // Words before the executed window are not covered.
        let wide = cb.begin - 4..cb.cursor();
        assert!(construction_lease(cb.key(), Some(&region), &wide).is_none());
    });
}

#[test]
fn rec_sealed_child_binds_the_executed_edge() {
    if !in_hooks_process("rec_sealed_child_binds_the_executed_edge") { return; }
    rig(|rig| {
        let child = rig.cb(1);
        child.set(CLOSED);
        child.draw();
        let (parent, _) = simple(rig, 0, 0);
        let call = parent.jump(&child, false);
        let record = build(rig, &[&parent, &child]);
        let site = Site::root(None, parent.id).child(call).unwrap();
        let found = budgeted(|| sealed_child(Some(&record), site, &child.span())).expect("the executed call's sealed child");
        assert_eq!((found.key.cb, found.key.id), (child.cb, child.id));
        // Another call site, another extent or no record binds nothing.
        let elsewhere = Site::root(None, parent.id).child(call + 4).unwrap();
        assert!(budgeted(|| sealed_child(Some(&record), elsewhere, &child.span())).is_none());
        assert!(budgeted(|| sealed_child(Some(&record), site, &(child.begin..child.cursor() - 4))).is_none());
        assert!(budgeted(|| sealed_child(None, site, &child.span())).is_none());
    });
}

#[test]
fn rec_child_credit_comes_from_the_recorded_edge() {
    if !in_hooks_process("rec_child_credit_comes_from_the_recorded_edge") { return; }
    rig(|rig| {
        let child = rig.cb(1);
        child.set(CLOSED);
        let (parent, _) = simple(rig, 0, 0);
        parent.jump(&child, false);
        let draw = parent.draw();
        publish_pass(build(rig, &[&parent, &child])).unwrap();
        assert_eq!(at(&parent, draw), Ok(1));
        assert_eq!(row("sw_child_sealed"), Some(1));
    });
}

#[test]
fn rec_fold_latches_the_governing_word_at_each_draw() {
    if !in_hooks_process("rec_fold_latches_the_governing_word_at_each_draw") { return; }
    rig(|rig| {
        // One pass: set, push, clear, restore. Each draw takes the last governing game value.
        let cb = rig.cb(0);
        cb.open(rig);
        cb.set(CLOSED);
        let first = cb.draw();
        cb.op(1);
        cb.clear_state();
        let cleared = cb.draw();
        cb.op(2);
        let restored = cb.draw();
        let record = build(rig, &[&cb]);
        let site = Site::root(None, cb.id);
        let mut local = Latched::new();
        local.apply(&Effect::Set(CLOSED, Origin::Packet(0))).unwrap();
        assert_eq!(budgeted(|| latch(&record, 0, site, first, 0, &local)), Ok(None));
        let mut state = Latched::new();
        state.apply(&Effect::Clear).unwrap();
        assert_eq!(budgeted(|| latch(&record, 0, site, cleared, 1, &state)), Ok(None));
        let mut wrong = Latched::new();
        wrong.apply(&Effect::Set(0, Origin::Packet(0))).unwrap();
        assert_eq!(budgeted(|| latch(&record, 0, site, restored, 2, &wrong)), Err(StampRefusal::StreamChanged));
        publish_pass(record).unwrap();
        let resolved = fold(&[cb.entry()]);
        let cell = cell(&resolved, 0, cb.span());
        assert_eq!(cell.at(first), Ok(1));
        assert_eq!(cell.at(cleared), Err(StampRefusal::Default));
        assert_eq!(cell.at(restored), Ok(1));
    });
}

#[test]
fn rec_fold_without_a_governing_word_is_unseeded() {
    if !in_hooks_process("rec_fold_without_a_governing_word_is_unseeded") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        cb.open(rig);
        let draw = cb.draw();
        let record = build(rig, &[&cb]);
        let site = Site::root(None, cb.id);
        assert_eq!(budgeted(|| latch(&record, 0, site, draw, 0, &Latched::new())), Ok(Some(StampRefusal::Unseeded)));
        publish_pass(record).unwrap();
        assert_eq!(at(&cb, draw), Err(StampRefusal::Unseeded));
    });
}

#[test]
fn rec_refused_pass_keeps_its_named_refusal() {
    if !in_hooks_process("rec_refused_pass_keeps_its_named_refusal") { return; }
    rig(|rig| {
        assert!(matches!(from_record(dp::Refusal::Budget), StampRefusal::SwSubmitBudget));
        for (k, (reason, expected)) in [
            (dp::Refusal::Secondary, StampRefusal::SwSecondaryClipWrite),
            (dp::Refusal::Grown, StampRefusal::Grown),
        ].into_iter().enumerate() {
            // One construction per reason: a second fold of one construction is a resubmission.
            let (cb, draw) = simple(rig, k as u64, CLOSED);
            let suffix = dp::RefusedSuffix { from: 0, reason, writes: dp::Refusal::WritesUnknown };
            retire_pass(accepted(0), None);
            publish_refused(construction(&cb), accepted(0), suffix).unwrap();
            assert_eq!(at(&cb, draw), Err(expected), "{reason:?}");
        }
        assert_eq!(row("sw_secondary_clip_write"), Some(1));
    });
}

#[test]
fn rec_passes_are_keyed_by_construction() {
    if !in_hooks_process("rec_passes_are_keyed_by_construction") { return; }
    rig(|rig| {
        let (a, draw_a) = simple(rig, 0, CLOSED);
        let (b, draw_b) = simple(rig, 1, CLOSED);
        let (c, draw_c) = simple(rig, 2, CLOSED);
        publish_pass(build_with(rig, &[&a], 0, false, |_| {})).unwrap();
        publish_pass(build_with(rig, &[&b], 1, false, |_| {})).unwrap();
        // Two jobs interleave and each is found by its own construction.
        assert!(matches!(budgeted(|| find_pass(a.key())), Found::Record(record, _) if record.accepted() == accepted(0)));
        assert!(matches!(budgeted(|| find_pass(b.key())), Found::Record(record, _) if record.accepted() == accepted(1)));
        // A pass that was already running when the capture armed has no record: it stays old.
        assert!(matches!(budgeted(|| find_pass(c.key())), Found::Absent));
        let resolved = fold(&[a.entry(), b.entry(), c.entry()]);
        assert_eq!(cell(&resolved, 0, a.span()).at(draw_a), Ok(1));
        assert_eq!(cell(&resolved, 1, b.span()).at(draw_b), Ok(1));
        assert!(cell(&resolved, 2, c.span()).at(draw_c).is_err());
        // The same acceptance twice, or two records for one construction, is ambiguous.
        assert_eq!(publish_pass(build_with(rig, &[&a], 0, false, |_| {})), Err(StampRefusal::UnmappedEntry));
        publish_pass(build_with(rig, &[&a], 5, false, |_| {})).unwrap();
        assert!(matches!(budgeted(|| find_pass(a.key())), Found::Ambiguous));
    });
}

#[test]
fn rec_unarmed_record_refuses_every_check() {
    if !in_hooks_process("rec_unarmed_record_refuses_every_check") { return; }
    rig(|rig| {
        let child = rig.cb(1);
        child.set(CLOSED);
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.set(CLOSED);
        cb.pair(&mut block, 0x204, CLOSED, true);
        let call = cb.jump(&child, false);
        let draw = cb.draw();
        let site = Site::root(None, cb.id);
        let span = cb.span();
        // Each check, with nothing published for this pass.
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Absent));
        assert_eq!(budgeted(|| lifetime(None, cb.key(), &span, None)), Err(StampRefusal::UnmappedEntry));
        let generation = super::record(slot(cb.cb), E).unwrap();
        assert_eq!(title_primary(None, &generation), None);
        assert_eq!(title_emit(None, cb.begin + 16, &[0]), None);
        assert_eq!(title_hook(None, cb.key(), &pair_of(&cb, 0)), Err(StampRefusal::SharedWriter));
        assert_eq!(author(Some(store_at(&cb, cb.begin + 16, 3)), None), None);
        assert!(construction_lease(cb.key(), None, &span).is_none());
        assert!(sealed_child(None, site.child(call).unwrap(), &child.span()).is_none());
        // The fold refuses by the name of the first check it reaches, and never credits a draw it cannot latch.
        let only_pairs = rig.cb(2);
        only_pairs.open(rig);
        let only_pairs_draw = only_pairs.draw();
        assert_eq!(at(&only_pairs, only_pairs_draw), Err(StampRefusal::SharedWriter));
        let only_draw = rig.cb(3);
        let only_draw_at = only_draw.draw();
        assert_eq!(at(&only_draw, only_draw_at), Err(StampRefusal::StreamChanged));
        // F1: a hook the record cannot vouch for, with no record at all, is the missing history (no sticky failure).
        // The sealed construction's own writes were walked (a draw, no memory write), so the epoch stays known.
        assert_eq!(at(&cb, draw), Err(StampRefusal::UnmappedEntry));
        assert_eq!(generation.failure.load(Acquire), 0);
        assert!(!writes_unknown(E));
    });
}

#[test]
fn rec_stamp_off_does_no_record_work() {
    if !in_hooks_process("rec_stamp_off_does_no_record_work") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        let capacity = PASS_LIST.lock().capacity();
        stop();
        WORK.set([0; 6]);
        let counts = COUNT.each_ref().map(|count| count.load(Relaxed));
        assert_eq!(publish_pass(Arc::clone(&record)), Err(StampRefusal::Unapplied));
        assert_eq!(publish_refused(construction(&cb), accepted(0), dp::RefusedSuffix { from: 0, reason: dp::Refusal::Budget,
            writes: dp::Refusal::WritesUnknown }), Err(StampRefusal::Unapplied));
        publish_lifecycle(0, cb.cb, 1, cb.begin..cb.end);
        retire_pass(accepted(0), None);
        retire_pass(accepted(0), Some(StampRefusal::MemoryWrite));
        assert!(!commit_pass(accepted(0)));
        assert!(live_records(E).is_empty());
        assert!(matches!(find_pass(cb.key()), Found::Absent));
        let prepared = prepare(GFX, &[cb.entry()]);
        apply(1, &prepared, &Default::default());
        assert_eq!(WORK.get(), [0; 6]);
        assert_eq!(PASS_LIST.lock().capacity(), capacity);
        assert_eq!(PASS_COUNT.load(Relaxed), 0);
        assert_eq!(COUNT.each_ref().map(|count| count.load(Relaxed)), counts);
    });
}

// ---------------------------------------------------------------------------
// The commit point, withdrawal, and the registry's refusals (7B.41)

fn credit(cell: &StampCell, draw: u64) -> Result<u8, StampRefusal> {
    walk_clip(cell, [draw].into_iter(), Past::No)
}

fn refused(reason: dp::Refusal) -> dp::RefusedSuffix {
    dp::RefusedSuffix { from: 0, reason, writes: dp::Refusal::WritesUnknown }
}

#[test]
fn rec_final_credit_waits_for_the_commit() {
    if !in_hooks_process("rec_final_credit_waits_for_the_commit") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        let cell = cell(&fold(&[cb.entry()]), 0, cb.span());
        // Published and folded: lookup and admission are provisional and pass, final credit is not given.
        assert_eq!(cell.at(draw), Ok(1));
        assert!(cell.recheck());
        assert_eq!(credit(&cell, draw), Err(StampRefusal::PassUncommitted));
        assert_eq!(StampRefusal::PassUncommitted.name(), "clip_stamp_pass_uncommitted");
        // The owner's publish returned Ok: the one commit point.
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit(&cell, draw), Ok(1));
        assert_eq!(cell.at(draw), Ok(1));
        // An unknown pass is never committed.
        assert!(!commit_pass(accepted(9)));
    });
}

#[test]
fn rec_withdrawal_refuses_every_use_by_its_name_and_commit_cannot_revive_it() {
    if !in_hooks_process("rec_withdrawal_refuses_every_use_by_its_name_and_commit_cannot_revive_it") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        let cell = cell(&fold(&[cb.entry()]), 0, cb.span());
        assert_eq!(cell.at(draw), Ok(1));
        assert!(cell.recheck());
        // Execution refused after the fold: the owner withdraws the pass by name.
        retire_pass(accepted(0), Some(StampRefusal::MemoryWrite));
        assert_eq!(cell.at(draw), Err(StampRefusal::MemoryWrite));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::MemoryWrite));
        assert!(!cell.recheck());
        assert!(!cell.admits(Some(Ok(1))));
        // A commit after the withdrawal changes nothing.
        assert!(!commit_pass(accepted(0)));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::MemoryWrite));
        assert_eq!(cell.at(draw), Err(StampRefusal::MemoryWrite));
        // The entry is replaced, not dropped: a later lookup of the same construction refuses by the name too.
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Refused(StampRefusal::MemoryWrite)));
    });
}

#[test]
fn rec_withdrawal_after_the_commit_still_stops_later_credit() {
    if !in_hooks_process("rec_withdrawal_after_the_commit_still_stops_later_credit") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        let cell = cell(&fold(&[cb.entry()]), 0, cb.span());
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit(&cell, draw), Ok(1));
        retire_pass(accepted(0), Some(StampRefusal::ShaderWriteUnknown));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::ShaderWriteUnknown));
        assert_eq!(cell.at(draw), Err(StampRefusal::ShaderWriteUnknown));
        // The first reason stays.
        retire_pass(accepted(0), Some(StampRefusal::Grown));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::ShaderWriteUnknown));
    });
}

#[test]
fn rec_retire_with_a_refusal_replaces_the_entry_and_without_one_settles_it() {
    if !in_hooks_process("rec_retire_with_a_refusal_replaces_the_entry_and_without_one_settles_it") { return; }
    rig(|rig| {
        let (a, draw_a) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        publish_pass(build_with(rig, &[&a], 0, false, |_| {})).unwrap();
        publish_pass(build_with(rig, &[&b], 1, false, |_| {})).unwrap();
        retire_pass(accepted(0), Some(StampRefusal::Resubmitted));
        // Refused(name), still there: PASS_COUNT keeps both, the same construction is not a gap to fold old.
        assert_eq!(PASS_COUNT.load(Relaxed), 2);
        assert!(matches!(budgeted(|| find_pass(a.key())), Found::Refused(StampRefusal::Resubmitted)));
        assert_eq!(at(&a, draw_a), Err(StampRefusal::Resubmitted));
        // Settled with no refusal: the record is no longer read.
        retire_pass(accepted(1), None);
        assert_eq!(PASS_COUNT.load(Relaxed), 1);
        assert!(matches!(budgeted(|| find_pass(b.key())), Found::Absent));
        // A refused entry is not a free slot for a record of the same acceptance.
        assert_eq!(publish_pass(build_with(rig, &[&a], 0, false, |_| {})), Err(StampRefusal::UnmappedEntry));
    });
}

#[test]
fn rec_publish_refused_replaces_an_accepted_pass() {
    if !in_hooks_process("rec_publish_refused_replaces_an_accepted_pass") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        let cell = cell(&fold(&[cb.entry()]), 0, cb.span());
        assert_eq!(cell.at(draw), Ok(1));
        // The same acceptance arrives refused (a pass still open at its submit): it replaces, it does not fail.
        assert_eq!(publish_refused(construction(&cb), accepted(0), refused(dp::Refusal::Unclosed)), Ok(()));
        assert_eq!(PASS_COUNT.load(Relaxed), 1);
        assert_eq!(cell.at(draw), Err(StampRefusal::SpotPassUnclosed));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::SpotPassUnclosed));
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Refused(StampRefusal::SpotPassUnclosed)));
        // No commit revives it, and a second refusal keeps the first name.
        assert!(!commit_pass(accepted(0)));
        assert_eq!(publish_refused(construction(&cb), accepted(0), refused(dp::Refusal::Budget)), Ok(()));
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Refused(StampRefusal::SpotPassUnclosed)));
        assert_eq!(credit(&cell, draw), Err(StampRefusal::SpotPassUnclosed));
    });
}

#[test]
fn rec_pass_open_at_submit_is_spot_pass_unclosed() {
    if !in_hooks_process("rec_pass_open_at_submit_is_spot_pass_unclosed") { return; }
    rig(|rig| {
        assert_eq!(from_record(dp::Refusal::Unclosed), StampRefusal::SpotPassUnclosed);
        assert_eq!(StampRefusal::SpotPassUnclosed.name(), "spot_pass_unclosed");
        // The record's own name for it is another one, and the pass the record could not prove keep theirs.
        assert_eq!(dp::Refusal::Unclosed.name(), "packet_consumed_unchecked");
        assert_eq!(from_record(dp::Refusal::Viewport), StampRefusal::UnmappedEntry);
        assert_eq!(from_record(dp::Refusal::Clear), StampRefusal::UnmappedEntry);
        let (cb, draw) = simple(rig, 0, CLOSED);
        publish_refused(construction(&cb), accepted(0), refused(dp::Refusal::Unclosed)).unwrap();
        assert_eq!(at(&cb, draw), Err(StampRefusal::SpotPassUnclosed));
    });
}

#[test]
fn rec_missing_history_is_counted_by_ues_detail() {
    if !in_hooks_process("rec_missing_history_is_counted_by_ues_detail") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let span = cb.span();
        assert_eq!(row("ue_history_lost"), Some(0));
        // No record for the construction: SW refuses the unmapped entry, UE counts ue_history_lost.
        assert_eq!(budgeted(|| lifetime(None, cb.key(), &span, None)), Err(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_history_lost"), Some(1));
        // A pass the record refused for an unproven snapshot, or its budget: UE's own detail names them.
        assert_eq!(row("ue_snapshot_unproven"), Some(0));
        publish_refused(construction(&cb), accepted(0), refused(dp::Refusal::Snapshot)).unwrap();
        assert_eq!(row("ue_snapshot_unproven"), Some(1));
        let (other, _) = simple(rig, 1, CLOSED);
        assert_eq!(row("ue_budget_exhausted"), Some(0));
        publish_refused(construction(&other), accepted(1), refused(dp::Refusal::Budget)).unwrap();
        assert_eq!(row("ue_budget_exhausted"), Some(1));
        assert_eq!(row("sw_submit_budget"), Some(0));
    });
}

// ---------------------------------------------------------------------------
// UE's record checks at the guest-submit fold (7B.42). Every test goes through `prepare` and `apply_walks`, the
// production path that `submit()` takes; none calls UE directly.

/// One submission through the production path: the prepare, then the ordered apply over `spans` (one walk per
/// entry, in order). The cells are the sealed walks' stamp cells.
fn submit(sequence: u64, entries: &[(u64, u32)], spans: &[Range<u64>]) -> (Prepared, Vec<StampCell>) {
    // The records were built over storage of the rig's mapping generation: the title's mapping is that one.
    crate::mem::MAP_GEN.store(STREAM.mapping, Release);
    let prepared = prepare(GFX, entries);
    let cells: Vec<StampCell> = spans.iter().map(|_| StampCell::default()).collect();
    apply_walks(sequence, &prepared, &|each| {
        for (ordinal, span) in spans.iter().enumerate() { each(ordinal as u32, span.clone(), &cells[ordinal]); }
    });
    (prepared, cells)
}

/// The pass whose clip word comes from a hooked pair of the setup block, so UE proves it from the setter receipt.
fn paired(rig: &Rig, k: u64) -> (Cb, u64) {
    let cb = rig.cb(k);
    let mut block = cb.open(rig);
    cb.pair(&mut block, 0x204, CLOSED, true);
    let draw = cb.draw();
    (cb, draw)
}

fn ue_bound(cell: &StampCell) -> bool { cell.walk.get().is_some_and(|walk| walk.ue.is_some()) }

#[test]
fn ue_fold_passes_a_proven_entry_and_credit_waits_for_the_commit() {
    if !in_hooks_process("ue_fold_passes_a_proven_entry_and_credit_waits_for_the_commit") { return; }
    rig(|rig| {
        let (first, _) = paired(rig, 0);
        let (cb, draw) = paired(rig, 1);
        publish_pass(build_with(rig, &[&first], 0, false, |_| {})).unwrap();
        publish_pass(build_with(rig, &[&cb], 1, false, |_| {})).unwrap();
        let (prepared, cells) = submit(1, &[first.entry(), cb.entry()], &[first.span(), cb.span()]);
        // UE decided on both entries in the same fold, and bound them.
        assert_eq!((prepared.ue.borrow().refusal(0), prepared.ue.borrow().refusal(1)), (None, None));
        assert!(ue_bound(&cells[0]) && ue_bound(&cells[1]));
        assert_eq!(cells[1].at(draw), Ok(1));
        assert!(cells[1].recheck());
        assert!(cells[1].admits(Some(Ok(1))));
        // Lookup and admission are provisional; final credit needs the owner's commit.
        assert_eq!(credit(&cells[1], draw), Err(StampRefusal::PassUncommitted));
        assert!(commit_pass(accepted(0)) && commit_pass(accepted(1)));
        assert_eq!(credit(&cells[1], draw), Ok(1));
        assert_eq!(cells[1].at(draw), Ok(1));
        // UE's check is asked at each use: a draw the record never issued is not this entry's.
        assert_eq!(cells[1].at(draw + 4), Err(StampRefusal::UnmappedEntry));
        // UE learns of a write it cannot name: every use of what it bound refuses, by its name for it.
        ue::mark_unknown(E);
        assert_eq!(cells[1].at(draw), Err(StampRefusal::WritesUnknown));
        assert!(!cells[1].admits(Some(Ok(1))));
        assert_eq!(credit(&cells[1], draw), Err(StampRefusal::WritesUnknown));
    });
}

#[test]
fn ue_fold_refuses_a_vetoed_draw_at_lookup_and_credit_and_only_that_draw() {
    if !in_hooks_process("ue_fold_refuses_a_vetoed_draw_at_lookup_and_credit_and_only_that_draw") { return; }
    rig(|rig| {
        // The record's first draw had its own writes refused (shader writes): the draw after it carries the veto.
        // SW's fold does not read that veto, so only UE's check of the record can refuse it.
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLOSED, true);
        let first = cb.draw();
        let second = cb.draw();
        VETO_FIRST.set(true);
        publish_pass(build(rig, &[&cb])).unwrap();
        VETO_FIRST.set(false);
        let (prepared, cells) = submit(1, &[cb.entry()], &[cb.span()]);
        assert_eq!(prepared.ue.borrow().refusal(0), None);
        assert_eq!(cells[0].at(first), Ok(1));
        assert_eq!(cells[0].at(second), Err(StampRefusal::ShaderWriteUnknown));
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit(&cells[0], first), Ok(1));
        assert_eq!(credit(&cells[0], second), Err(StampRefusal::ShaderWriteUnknown));
    });
}

#[test]
fn ue_fold_without_a_record_refuses_by_ues_name() {
    if !in_hooks_process("ue_fold_without_a_record_refuses_by_ues_name") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        assert_eq!(row("ue_snapshot_unproven"), Some(0));
        let (prepared, cells) = submit(1, &[cb.entry()], &[cb.span()]);
        // No record was published for the entry: UE has nothing to lease and refuses it, by name.
        assert_eq!(prepared.ue.borrow().refusal(0), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_snapshot_unproven"), Some(1));
        assert!(cells[0].at(draw).is_err());
        assert!(!cells[0].admits(Some(Ok(1))));
        assert!(credit(&cells[0], draw).is_err());
        assert!(!ue_bound(&cells[0]));
    });
}

#[test]
fn ue_fold_stamp_off_makes_no_ue_call() {
    if !in_hooks_process("ue_fold_stamp_off_makes_no_ue_call") { return; }
    rig(|rig| {
        let (cb, _) = paired(rig, 0);
        publish_pass(build(rig, &[&cb])).unwrap();
        // The armed control: the same submission does UE work.
        ue::reset_work();
        let _ = submit(1, &[cb.entry()], &[cb.span()]);
        assert!(ue::work_counts().iter().sum::<usize>() > 0);
        let before = ["ue_snapshot_unproven", "ue_identity_ambiguous", "ue_contended"].map(row);
        stop();
        ue::reset_work();
        let capacity = PASS_LIST.lock().capacity();
        let (prepared, cells) = submit(2, &[cb.entry()], &[cb.span()]);
        assert_eq!(ue::work_counts(), [0; 8]);
        assert!(matches!(*prepared.ue.borrow(), ue::submit::Ue::Off));
        assert!(cells[0].walk.get().is_none());
        assert_eq!(PASS_LIST.lock().capacity(), capacity);
        arm(E, true);
        assert_eq!(["ue_snapshot_unproven", "ue_identity_ambiguous", "ue_contended"].map(row), before.map(|_| Some(0)));
    });
}

#[test]
fn ue_fold_contended_state_refuses_by_name_without_waiting() {
    if !in_hooks_process("ue_fold_contended_state_refuses_by_name_without_waiting") { return; }
    rig(|rig| {
        let (cb, draw) = paired(rig, 0);
        publish_pass(build(rig, &[&cb])).unwrap();
        assert_eq!(row("ue_contended"), Some(0));
        assert_eq!(row("ue_shadow_unknown"), Some(0));
        // The ordered state is held: the apply must not wait for it (a wait here never returns).
        let (prepared, cells) = ue::with_state_held(E, || submit(1, &[cb.entry()], &[cb.span()]));
        assert_eq!(prepared.ue.borrow().refusal(0), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_contended"), Some(1));
        // The writes of what ran are unknown from here on.
        assert!(row("ue_shadow_unknown").unwrap() >= 1);
        assert!(cells[0].at(draw).is_err());
        assert!(!cells[0].admits(Some(Ok(1))));
        assert!(commit_pass(accepted(0)));
        assert!(credit(&cells[0], draw).is_err());
    });
}

#[test]
fn ue_fold_host_apply_order_alone_is_no_game_edge() {
    if !in_hooks_process("ue_fold_host_apply_order_alone_is_no_game_edge") { return; }
    rig(|rig| {
        // The submit owner has fed no sealed game receipt and no sync edge: only the host's own apply order exists.
        ue::submit::edge_seam(false);
        let (first, _) = paired(rig, 0);
        let (cb, draw) = paired(rig, 1);
        publish_pass(build_with(rig, &[&first], 0, false, |_| {})).unwrap();
        publish_pass(build_with(rig, &[&cb], 1, false, |_| {})).unwrap();
        assert_eq!(row("ue_serial_unread"), Some(0));
        let (prepared, cells) = submit(1, &[first.entry(), cb.entry()], &[first.span(), cb.span()]);
        // Neither entry is proven by an order UE only got from the host: with no game words of the submit call, both
        // are refused by name (`ue_serial_unread`), never by the host's own order.
        assert_eq!(prepared.ue.borrow().refusal(0), Some(StampRefusal::UnmappedEntry));
        assert_eq!(prepared.ue.borrow().refusal(1), Some(StampRefusal::UnmappedEntry));
        assert!(row("ue_serial_unread").unwrap() >= 1);
        assert!(!ue_bound(&cells[0]) && !ue_bound(&cells[1]));
        assert!(cells[1].at(draw).is_err());
        assert!(!cells[1].admits(Some(Ok(1))));
        assert!(commit_pass(accepted(1)));
        assert!(credit(&cells[1], draw).is_err());
    });
}

#[test]
fn ue_fold_ignores_an_older_unretired_record_of_the_same_entry_index() {
    if !in_hooks_process("ue_fold_ignores_an_older_unretired_record_of_the_same_entry_index") { return; }
    rig(|rig| {
        // An older submission's pass (submission 1, entry 0) that its owner has not retired, over another buffer.
        let (old, _) = paired(rig, 0);
        let (cb, draw) = paired(rig, 1);
        fixture::SUBMISSION.set(1);
        publish_pass(build_with(rig, &[&old], 0, false, |_| {})).unwrap();
        // This submission (2) has its own pass at the same entry index.
        fixture::SUBMISSION.set(2);
        publish_pass(build_with(rig, &[&cb], 0, false, |_| {})).unwrap();
        let unknown = row("ue_shadow_unknown");
        let (prepared, cells) = submit(2, &[cb.entry()], &[cb.span()]);
        // Two records for entry 0 are live, but only one is this submission's: it is bound, not ambiguous.
        assert_eq!(prepared.ue.borrow().refusal(0), None, "{}", prepared.ue.borrow().why(0));
        assert!(ue_bound(&cells[0]));
        assert_eq!(row("ue_shadow_unknown"), unknown);
        assert_eq!(cells[0].at(draw), Ok(1));
    });
}

#[test]
fn ue_fold_picks_its_own_submissions_record_when_the_title_reuses_the_buffer() {
    if !in_hooks_process("ue_fold_picks_its_own_submissions_record_when_the_title_reuses_the_buffer") { return; }
    rig(|rig| {
        // The same command buffer, recorded for submission 1 and again for submission 2; the owner of the first has
        // not retired it (SW's own registry still calls two passes of one buffer ambiguous, so this asks UE's pick).
        let (cb, _) = paired(rig, 0);
        fixture::SUBMISSION.set(1);
        let first = build_with(rig, &[&cb], 0, false, |_| {});
        fixture::SUBMISSION.set(2);
        let second = build_with(rig, &[&cb], 0, false, |_| {});
        let records = [Arc::clone(&first), Arc::clone(&second)];
        let entries = [cb.entry()];
        // The last submission UE applied was 1: the records shown to UE's prepare are the next submission's.
        ue::submit::applied_seam(1);
        let shown = ue::submit::candidates(&records, E, &entries, 1);
        assert!(shown.len() == 1 && shown[0].accepted().submission == 2);
        // At apply the sequence is known: one record, the one of that sequence.
        assert!(ue::submit::passes_of(&records, E, 2)[0].as_ref().is_some_and(|record| record.accepted().submission == 2));
        assert!(ue::submit::passes_of(&records, E, 1)[0].as_ref().is_some_and(|record| record.accepted().submission == 1));
        assert!(ue::submit::passes_of(&records, E, 3)[0].is_none());
        // The slot a record fills is its own: of several records of one entry in a submission, none is taken.
        let three = [Arc::clone(&second), Arc::clone(&second), Arc::clone(&second)];
        assert!(ue::submit::passes_of(&three, E, 2)[0].is_none());
        // A record of another buffer at that entry index is not shown at all.
        let (other, _) = paired(rig, 1);
        assert!(ue::submit::candidates(&records, E, &[other.entry()], 1).is_empty());
    });
}

#[test]
fn rec_named_table_is_race_free_and_a_full_table_has_its_own_name() {
    if !in_hooks_process("rec_named_table_is_race_free_and_a_full_table_has_its_own_name") { return; }
    // One name asked by many threads at once takes one slot, and they all get the same refusal.
    let start = std::sync::Barrier::new(8);
    let got: Vec<Vec<StampRefusal>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8).map(|_| scope.spawn(|| {
            start.wait();
            (0..200).map(|_| StampRefusal::named("racer")).collect::<Vec<_>>()
        })).collect();
        handles.into_iter().map(|handle| handle.join().unwrap()).collect()
    });
    let racer = got[0][0];
    assert!(got.iter().flatten().all(|reason| *reason == racer));
    assert_eq!(racer.name(), "racer");
    assert_eq!(sw::named_slots("racer"), 1);
    // The table holds `NAMED` names; each is its own refusal under its own name.
    const OTHERS: [&str; 15] = ["n01", "n02", "n03", "n04", "n05", "n06", "n07", "n08", "n09", "n10", "n11", "n12", "n13", "n14", "n15"];
    let reasons: Vec<StampRefusal> = OTHERS.iter().map(|name| StampRefusal::named(name)).collect();
    for (name, reason) in OTHERS.iter().zip(&reasons) { assert_eq!(reason.name(), *name); }
    // Full: a new name is refused as its own fixed refusal, not as an uncommitted pass.
    let over = StampRefusal::named("one_too_many");
    assert_eq!(over.name(), "clip_stamp_named_overflow");
    assert_ne!(over.name(), StampRefusal::PassUncommitted.name());
    // A name the table already holds still resolves to its own slot.
    assert_eq!(StampRefusal::named("racer"), racer);
    assert_eq!(StampRefusal::named("n07"), reasons[6]);
    // The overflow is a withdrawal like any other: it reaches the registry's uses by that name.
    assert_eq!(StampRefusal::named("another_new_name"), over);
}

#[test]
fn rec_named_withdrawal_reaches_every_use_by_exactly_its_name_and_the_first_stays() {
    if !in_hooks_process("rec_named_withdrawal_reaches_every_use_by_exactly_its_name_and_the_first_stays") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (other, other_draw) = simple(rig, 1, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        publish_pass(build_with(rig, &[&other], 1, false, |_| {})).unwrap();
        let resolved = fold(&[cb.entry(), other.entry()]);
        let cell = cell(&resolved, 0, cb.span());
        let other_cell = self::cell(&resolved, 1, other.span());
        assert_eq!(cell.at(draw), Ok(1));
        assert_eq!(other_cell.at(other_draw), Ok(1));
        // The registry's own refusal of a pass, by a name, replaces an accepted pass the same way. The earlier
        // entry does not rest on the later one: it still folds and credits.
        assert_eq!(publish_refused_named(construction(&other), accepted(1), "frame_state_changed"), Ok(()));
        assert_eq!(other_cell.at(other_draw).unwrap_err().name(), "frame_state_changed");
        assert_eq!(credit(&other_cell, other_draw).unwrap_err().name(), "frame_state_changed");
        assert_eq!(cell.at(draw), Ok(1));
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit(&cell, draw), Ok(1));
        // The owner withdraws the pass by an execution refusal of its own, a name the capture has no variant for.
        retire_pass(accepted(0), Some(StampRefusal::named("read_set_changed")));
        let name = |result: Result<u8, StampRefusal>| result.unwrap_err().name();
        assert_eq!(name(cell.at(draw)), "read_set_changed");
        assert_eq!(name(credit(&cell, draw)), "read_set_changed");
        assert!(!cell.recheck());
        assert!(!cell.admits(Some(Ok(1))));
        // A second withdrawal by another name keeps the first, and so does the same name asked again.
        retire_pass(accepted(0), Some(StampRefusal::named("write_set_changed")));
        assert_eq!(name(cell.at(draw)), "read_set_changed");
        assert_eq!(name(credit(&cell, draw)), "read_set_changed");
        assert_eq!(StampRefusal::named("read_set_changed"), StampRefusal::named("read_set_changed"));
        assert_ne!(StampRefusal::named("read_set_changed"), StampRefusal::named("write_set_changed"));
        // A name the capture already has is that refusal, not a new one.
        assert_eq!(StampRefusal::named("clip_stamp_grown"), StampRefusal::Grown);
        // A later lookup of the same construction refuses by the name too, and a commit revives nothing.
        assert!(matches!(budgeted(|| find_pass(cb.key())), Found::Refused(reason) if reason.name() == "read_set_changed"));
        assert!(!commit_pass(accepted(0)));
        // The later entry was refused by its own name first, and that name stays whatever the earlier one does.
        assert_eq!(name(other_cell.at(other_draw)), "frame_state_changed");
    });
}

// ---------------------------------------------------------------------------
// 7B.44: the SW title hooks check against the shared record. The title's own capture of each producer, emit,
// patch and hook is compared with what the record holds; neither stands in for the other.

fn header_words(block: &Block, count: u32) -> [u32; 4] {
    [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), block.table as u32, (block.table >> 32) as u32, count]
}

fn journal_of(cb: &Cb) -> Arc<Generation> { super::record(slot(cb.cb), E).unwrap() }

/// A hook as the title's helper makes it: the pair and the count are stored, then the hook fires at `site`.
fn fire(cb: &Cb, block: &Block, pair_index: u32, site: u64, store_pair: bool) {
    if store_pair {
        put32(block.table + u64::from(pair_index) * 8, 0x204);
        put32(block.table + u64::from(pair_index) * 8 + 4, CLOSED);
        put32(block.packet + 12, pair_index + 1);
    }
    put32(cb.encoder + 0xfc, CLOSED);
    put32(cb.cb + 0x218 + 0x24, 16 - (pair_index + 1));
    put32(cb.cb + 0x218 + 0x34, 16);
    hook(E, site, cb.encoder);
}

#[test]
fn hk_h1_a_producer_binds_on_the_fiber_generation_only() {
    // The fiber generation is the game fiber object's own: it never depends on the host thread.
    assert_eq!(bound_producer((true, 9)), Some(Producer(9)));
    // Fiber lifetimes not active (generation 0) and a plain host thread have no producer, whatever their serial.
    assert_eq!(bound_producer((true, 0)), None);
    assert_eq!(bound_producer((false, 9)), None);
    assert_eq!(bound_producer((false, 0)), None);
    title_job(None);
    assert_eq!(title_producer(), None, "a test thread runs no fiber");
}

#[test]
fn hk_h1_a_job_with_no_fiber_is_refused_by_name_everywhere() {
    if !in_hooks_process("hk_h1_a_job_with_no_fiber_is_refused_by_name_everywhere") { return; }
    rig(|rig| {
        title_job(None);
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        let set = cb.set(CLOSED);
        let generation = journal_of(&cb);
        assert_eq!(generation.primary, None);
        // No producer: the construction has no primary, the emit has no author, the hook is refused.
        assert_eq!(title_life(E, cb.cb, cb.id).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, set, &words_at(set, set + 12)).err(), Some(StampRefusal::SharedWriter));
        cb.pair(&mut block, 0x204, CLOSED, true);
        assert!(generation.journal.lock().pairs.is_empty());
        assert_eq!(generation.check(), Err(StampRefusal::SharedWriter));
        assert_eq!(setter_receipt(E, cb.cb, cb.id, block.packet, 6).err(), Some(StampRefusal::SharedWriter));
        // A patch by such a job is journaled without an author, and the header refuses.
        let other = rig.cb(1);
        let block = other.block(rig);
        patch_header(E, block.packet, PatchField::Count, [1, 0]);
        assert_eq!(emit_receipt(E, other.cb, other.id, block.packet, &header_words(&block, 1)).err(), Some(StampRefusal::SharedWriter));
    });
}

#[test]
fn hk_title_primary_checks_the_titles_capture_against_the_record() {
    if !in_hooks_process("hk_title_primary_checks_the_titles_capture_against_the_record") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        // The title's capture of the construction and the record's lifetime name one producer.
        let life = title_life(E, cb.cb, cb.id).unwrap();
        assert_eq!((life.producer, life.history), (PRODUCER, Ok(())));
        let generation = journal_of(&cb);
        assert_eq!(title_primary(Some(&record), &generation), Some(Producer(PRODUCER)));
        // A construction made by another job is another producer: the record names 7, the capture 9.
        title_job(Some(9));
        let other = Generation::new(cb.key());
        title_job(Some(PRODUCER));
        assert_eq!(other.primary, Some(Producer(9)));
        assert_eq!(title_primary(Some(&record), &other), None);
        // Another job writing into the buffer breaks the history of the lifetime, by name.
        title_job(Some(9));
        cb.set(CLOSED);
        title_job(Some(PRODUCER));
        let life = title_life(E, cb.cb, cb.id).unwrap();
        assert_eq!((life.producer, life.history), (PRODUCER, Err(StampRefusal::SharedWriter)));
        // The title's lifetime is keyed on the construction's generation.
        assert_eq!(title_life(E, cb.cb, cb.id + 1).err(), Some(StampRefusal::Grown));
    });
}

#[test]
fn hk_title_emit_needs_the_journal_and_the_record_to_agree() {
    if !in_hooks_process("hk_title_emit_needs_the_journal_and_the_record_to_agree") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let record = build(rig, &[&cb]);
        let set = cb.begin + 16;
        let words = [pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED];
        let region = budgeted(|| RegionIndex::new(&record, 0, Site::root(None, cb.id))).unwrap();
        let recorded = title_emit(Some(&region), set, &words);
        let journaled = store_at(&cb, set, 3);
        assert_eq!(recorded, Some(journaled));
        assert_eq!(author(Some(journaled), recorded), Some(journaled));
        // A record with another invocation or producer, no record, or no journal entry names no author.
        let skewed = Store { invocation: journaled.invocation + 1, ..journaled };
        assert_eq!(author(Some(journaled), Some(skewed)), None);
        assert_eq!(author(Some(journaled), Some(Store { producer: Producer(PRODUCER + 1), ..journaled })), None);
        assert_eq!(author(Some(journaled), None), None);
        assert_eq!(author(None, recorded), None);
    });
}

#[test]
fn hk_a_record_that_disagrees_with_the_journal_refuses_the_fold() {
    if !in_hooks_process("hk_a_record_that_disagrees_with_the_journal_refuses_the_fold") { return; }
    rig(|rig| {
        let (agree, agree_draw) = simple(rig, 0, CLOSED);
        publish_pass(build_with(rig, &[&agree], 0, false, |_| {})).unwrap();
        assert_eq!(at(&agree, agree_draw), Ok(1));
        retire_pass(accepted(0), None);
        // The record's emits carry other invocations than the title's own journal: no author, by name.
        SKEW.set(5);
        let (cb, draw) = simple(rig, 1, CLOSED);
        publish_pass(build(rig, &[&cb])).unwrap();
        SKEW.set(0);
        assert_eq!(at(&cb, draw), Err(StampRefusal::SharedWriter));
    });
}

#[test]
fn hk_emit_receipt_names_the_titles_author_at_a_packet_boundary() {
    if !in_hooks_process("hk_emit_receipt_names_the_titles_author_at_a_packet_boundary") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let first = [pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED];
        let second = [pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x205, 3];
        let both: Vec<u32> = first.iter().chain(&second).copied().collect();
        let at = cb.hle(&both);
        let receipt = emit_receipt(E, cb.cb, cb.id, at, &first).unwrap();
        assert_eq!((receipt.producer, receipt.destination, &*receipt.words), (PRODUCER, at, &first[..]));
        assert!(receipt.invocation != 0 && receipt.site != 0);
        // Both packets of one emit are one invocation, split at the decoded boundary.
        let next = emit_receipt(E, cb.cb, cb.id, at + 12, &second).unwrap();
        assert_eq!(next.invocation, receipt.invocation);
        // Not a boundary, not the decoded length, other words, nothing emitted there, another generation: no author.
        assert_eq!(emit_receipt(E, cb.cb, cb.id, at + 4, &first[1..]).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, at, &both).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, at, &[first[0], 0x204, 0]).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, at + 24, &first).err(), Some(StampRefusal::SharedWriter));
        assert_eq!(emit_receipt(E, cb.cb, cb.id + 1, at, &first).err(), Some(StampRefusal::Grown));
        // Another job's packet carries its own producer, so the record can refuse a clip write by it.
        title_job(Some(9));
        let theirs = cb.set(CLOSED);
        title_job(Some(PRODUCER));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, theirs, &first).unwrap().producer, 9);
    });
}

#[test]
fn hk_h2_header_words_come_from_the_titles_patch_receipts() {
    if !in_hooks_process("hk_h2_header_words_come_from_the_titles_patch_receipts") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.block(rig);
        cb.pair(&mut block, 0x10f, 20, false);
        cb.pair(&mut block, 0x110, 21, false);
        // The emit wrote count 0. The title's AddRegisters patch left the resulting word 2: that is the header.
        let mut receipt = emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 2)).unwrap();
        assert_eq!(receipt.producer, PRODUCER);
        assert_eq!(&*receipt.words, &header_words(&block, 2)[..]);
        // A count nothing explains, or the stale emitted one, refuses at the header.
        for count in [0, 1, 3] {
            assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, count)).err(),
                Some(StampRefusal::BlockCount), "count {count}");
        }
        // The patch holds the resulting word: a later patch by the same producer replaces it.
        patch_header(E, block.packet, PatchField::Count, [5, 0]);
        receipt = emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 5)).unwrap();
        assert_eq!(receipt.words[3], 5);
        assert_eq!(journal_of(&cb).journal.lock().patches.len(), 1);
        // The address words (1 and 2) come from the title's SetAddress patch the same way.
        let moved = Block { table: block.table + 0x40, ..block };
        patch_header(E, block.packet, PatchField::Address, [moved.table as u32, (moved.table >> 32) as u32]);
        assert!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&moved, 5)).is_ok());
        assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 5)).err(), Some(StampRefusal::BlockCount));
        // A patch by another producer on the header is never filtered out, even if it left the same words.
        assert_eq!(row("sw_secondary_clip_write"), Some(0));
        title_job(Some(9));
        patch_header(E, block.packet, PatchField::Count, [5, 0]);
        title_job(Some(PRODUCER));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&moved, 5)).err(), Some(StampRefusal::SwSecondaryClipWrite));
        assert_eq!(row("sw_secondary_clip_write"), Some(1));
    });
}

#[test]
fn hk_h3_a_patch_is_journaled_only_inside_exactly_one_live_generation() {
    if !in_hooks_process("hk_h3_a_patch_is_journaled_only_inside_exactly_one_live_generation") { return; }
    rig(|rig| {
        let a = rig.cb(0);
        let b = rig.cb(1);
        let patches = |cb: &Cb| journal_of(cb).journal.lock().patches.len();
        // In no generation: nothing is journaled. Straddling the end of one: not inside it.
        patch_header(E, rig.base + 0x9800, PatchField::Count, [1, 0]);
        patch_header(E, a.end - 8, PatchField::Count, [1, 0]);
        assert_eq!((patches(&a), patches(&b)), (0, 0));
        // Inside exactly one: that one holds the patch, and the other does not.
        patch_header(E, a.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!((patches(&a), patches(&b)), (1, 0));
        // A retired generation is never taken, and nor is the retired one of a reused slot.
        let old = journal_of(&b);
        invalidate(E, b.cb);
        patch_header(E, b.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!(old.journal.lock().patches.len(), 0);
        let again = rig.cb(1);
        assert_ne!(again.id, b.id);
        patch_header(E, again.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!((old.journal.lock().patches.len(), patches(&again)), (0, 1));
        // Two live generations that both hold the header are ambiguous: both refuse, and nothing is journaled.
        let overlap = rig.base + 0x9000;
        construct(E, overlap, a.begin + 0x20, a.end + 0x20);
        let held = journal_of(&a);
        assert_eq!(held.check(), Ok(()));
        patch_header(E, a.begin + 0x80, PatchField::Count, [2, 0]);
        assert_eq!(held.check(), Err(StampRefusal::SharedWriter));
        let table = TABLE.get().unwrap();
        let second = super::record(&table.slots[table.probe(overlap).unwrap()], E).unwrap();
        assert_eq!(second.check(), Err(StampRefusal::SharedWriter));
        assert_eq!(held.journal.lock().patches.len(), 1);
    });
}

#[test]
fn hk_install_completion_completes_at_the_hook() {
    if !in_hooks_process("hk_install_completion_completes_at_the_hook") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLOSED, true);
        // The hook site is the return of the append helper: the pair and the count are stored, so the receipt is
        // complete as soon as the hook returns. Nothing is left open.
        let generation = journal_of(&cb);
        assert_eq!(generation.journal.lock().pairs.len(), 1);
        let facts = setter_receipt(E, cb.cb, cb.id, block.packet, 6).unwrap();
        assert_eq!(facts, SetterFacts {
            producer: PRODUCER, encoder: cb.encoder, encoder_cb: cb.cb, invocation: facts.invocation,
            site: crate::gpu::native_pass::clip::RESET, index: 6, table: block.table, map_gen: facts.map_gen,
            pair_address: block.table + 48, committed_pair: [0x204, CLOSED], count_address: block.packet + 12,
            committed_count: 7, cached_address: cb.encoder + 0xfc, cached_word: CLOSED,
            data_cb: facts.data_cb, data_begin: facts.data_begin, data_end: facts.data_end,
        });
        // The data window the hook captured (the rig's data object and its bounds), for C2-W's pair_window check.
        assert_eq!((facts.data_cb, facts.data_begin, facts.data_end), (rig.base + 0xc000, rig.base + 0xc100, rig.base + 0xcf00));
        assert!(facts.invocation != 0);
        // One hook per block and index; any other has no receipt.
        assert_eq!(setter_receipt(E, cb.cb, cb.id, block.packet, 5).err(), Some(StampRefusal::PairUnreceipted));
        assert_eq!(setter_receipt(E, cb.cb, cb.id, block.packet + 4, 6).err(), Some(StampRefusal::PairUnreceipted));
        assert_eq!(generation.check(), Ok(()));
        // The same pair completed twice is a duplicate receipt.
        fire(&cb, &block, 6, crate::gpu::native_pass::clip::RESET, false);
        assert_eq!(generation.check(), Err(StampRefusal::PairUnreceipted));
    });
}

#[test]
fn hk_install_completion_refuses_what_the_hook_cannot_prove() {
    if !in_hooks_process("hk_install_completion_refuses_what_the_hook_cannot_prove") { return; }
    rig(|rig| {
        // A hook anywhere but the three sites is no hook of the title.
        let a = rig.cb(0);
        let block = a.block(rig);
        fire(&a, &block, 0, 0x1234, true);
        assert_eq!(journal_of(&a).check(), Err(StampRefusal::HookCapture));
        // The old reading ("before the append"): the pair is not stored yet, so the hook proves nothing.
        let b = rig.cb(1);
        let block = b.block(rig);
        fire(&b, &block, 0, crate::gpu::native_pass::clip::OPEN, false);
        assert_eq!(journal_of(&b).check(), Err(StampRefusal::HookCapture));
        assert!(journal_of(&b).journal.lock().pairs.is_empty());
        // At each of the three sites a stored pair completes.
        for (k, site) in [crate::gpu::native_pass::clip::RESET, crate::gpu::native_pass::clip::OPEN,
            crate::gpu::native_pass::clip::CLOSE].into_iter().enumerate() {
            let cb = rig.cb(2 + k as u64);
            let block = cb.block(rig);
            fire(&cb, &block, 0, site, true);
            assert_eq!(setter_receipt(E, cb.cb, cb.id, block.packet, 0).map(|facts| facts.site), Ok(site));
        }
    });
}

#[test]
fn hk_interleaved_jobs_are_keyed_by_producer_and_encoder() {
    if !in_hooks_process("hk_interleaved_jobs_are_keyed_by_producer_and_encoder") { return; }
    rig(|rig| {
        // Two lights' passes run as separate jobs that interleave and park mid-pass: one buffer and one encoder each.
        title_job(Some(7));
        let a = rig.cb(0);
        title_job(Some(9));
        let b = rig.cb(1);
        title_job(Some(7));
        let mut block_a = a.open(rig);
        title_job(Some(9));
        let mut block_b = b.open(rig);
        title_job(Some(7));
        a.pair(&mut block_a, 0x204, CLOSED, true);
        title_job(Some(9));
        b.pair(&mut block_b, 0x204, CLOSED, true);
        title_job(Some(7));
        let draw_a = a.draw();
        title_job(Some(9));
        let draw_b = b.draw();
        let (pair_a, pair_b) = (pair_of(&a, 0), pair_of(&b, 0));
        assert_eq!((pair_a.store.producer, pair_a.encoder), (Producer(7), a.encoder));
        assert_eq!((pair_b.store.producer, pair_b.encoder), (Producer(9), b.encoder));
        publish_pass(build_with(rig, &[&a], 0, false, |_| {})).unwrap();
        publish_pass(build_with(rig, &[&b], 1, false, |_| {})).unwrap();
        let resolved = fold(&[a.entry(), b.entry()]);
        assert_eq!(cell(&resolved, 0, a.span()).at(draw_a), Ok(1));
        assert_eq!(cell(&resolved, 1, b.span()).at(draw_b), Ok(1));
        // A second producer on one buffer is not credited: its writes carry its own producer.
        title_job(Some(7));
        let c = rig.cb(2);
        c.set(CLOSED);
        title_job(Some(9));
        let theirs = c.set(CLOSED);
        title_job(Some(PRODUCER));
        assert_eq!(store_at(&c, theirs, 3).producer, Producer(9));
        assert_eq!(title_life(E, c.cb, c.id).unwrap().history, Err(StampRefusal::SharedWriter));
        assert_eq!(title_life(E, a.cb, a.id).map(|life| (life.producer, life.history)), Ok((7, Ok(()))));
        assert_eq!(title_life(E, b.cb, b.id).map(|life| (life.producer, life.history)), Ok((9, Ok(()))));
    });
}

#[test]
fn hk_a_pass_in_flight_when_the_capture_armed_stays_old() {
    if !in_hooks_process("hk_a_pass_in_flight_when_the_capture_armed_stays_old") { return; }
    rig(|rig| {
        // The buffer was built before the capture armed: it has no generation, whoever writes it later.
        stop();
        let (cb, begin) = (rig.base + 0x1000 + 5 * 0x300, rig.base + 0x4000 + 5 * 0x400);
        let encoder = rig.base + 0x8000 + 5 * 0x100;
        for (at, value) in [(cb, begin), (cb + 8, begin + 0x400), (cb + 16, begin), (cb + 24, begin + 0x400), (cb + 0x200, rig.base + 0xc000), (encoder, cb)] {
            put64(at, value);
        }
        construct(E, cb, begin, begin + 0x400);
        arm(E, true);
        assert_eq!(row("ue_history_lost"), Some(0));
        assert!(begin_emit(E, cb).is_none());
        assert_eq!(title_life(E, cb, 1).err(), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_history_lost"), Some(1));
        assert_eq!(emit_receipt(E, cb, 1, begin, &[0x8000_0000]).err(), Some(StampRefusal::UnmappedEntry));
        assert_eq!(setter_receipt(E, cb, 1, begin, 0).err(), Some(StampRefusal::UnmappedEntry));
        // Its hooks and patches have nobody to credit.
        put32(encoder + 0xfc, CLOSED);
        hook(E, crate::gpu::native_pass::clip::RESET, encoder);
        patch_header(E, begin + 0x40, PatchField::Count, [1, 0]);
        assert!(TABLE.get().unwrap().probe(cb).is_none());
    });
}

#[test]
fn hk_stamp_off_does_no_title_hook_work() {
    if !in_hooks_process("hk_stamp_off_does_no_title_hook_work") { return; }
    rig(|rig| {
        let cb = rig.cb(0);
        let mut block = cb.open(rig);
        cb.pair(&mut block, 0x204, CLOSED, true);
        let set = cb.set(CLOSED);
        let generation = journal_of(&cb);
        // The armed control: the same calls do work.
        WORK.set([0; 6]);
        JOB_READS.set(0);
        let _ = cb.set(CLOSED);
        assert!(JOB_READS.get() > 0 && WORK.get().iter().sum::<usize>() > 0);
        let shape = || {
            let journal = generation.journal.lock();
            (journal.pairs.len(), journal.patches.len(), journal.packets.len(), generation.invocations.load(Relaxed))
        };
        let before = shape();
        let counts = COUNT.each_ref().map(|count| count.load(Relaxed));
        stop();
        WORK.set([0; 6]);
        JOB_READS.set(0);
        assert!(begin_emit(E, cb.cb).is_none());
        finish_emit(None, E, cb.cb, set, &[0x8000_0000]);
        fire(&cb, &block, 7, crate::gpu::native_pass::clip::RESET, true);
        patch_header(E, block.packet, PatchField::Count, [9, 0]);
        construct(E, cb.cb, cb.begin, cb.end);
        assert_eq!(title_life(E, cb.cb, cb.id).err(), Some(StampRefusal::Unapplied));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, set, &[0x8000_0000]).err(), Some(StampRefusal::Unapplied));
        assert_eq!(setter_receipt(E, cb.cb, cb.id, block.packet, 6).err(), Some(StampRefusal::Unapplied));
        // No allocation or copy, no counter, no read of the job's producer, and the journal is untouched.
        assert_eq!(WORK.get(), [0; 6]);
        assert_eq!(JOB_READS.get(), 0);
        assert_eq!(COUNT.each_ref().map(|count| count.load(Relaxed)), counts);
        assert_eq!(shape(), before);
    });
}

// ---------------------------------------------------------------------------
// 7B.44b: the title's own header patch writers (agc_cmd.rs) feed the journal. These go through the real HLE
// functions, not through `patch_header`.

#[test]
fn hk_title_patch_writers_explain_the_count_and_address_words() {
    if !in_hooks_process("hk_title_patch_writers_explain_the_count_and_address_words") { return; }
    use crate::hle::libs::agc_cmd as cmd;
    rig(|rig| {
        let cb = rig.cb(0);
        let block = cb.block(rig);
        let patches = || journal_of(&cb).journal.lock().patches.len();
        // The emit wrote count 0; the title's AddRegisters patch left 2. Before the writers fed the journal the
        // header refused (`clip_stamp_block_count`); now the patch is the explanation.
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchAddRegisters(block.packet, 2) }, 0);
        assert_eq!(patches(), 1);
        let receipt = emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 2)).unwrap();
        assert_eq!((receipt.producer, receipt.words[3]), (PRODUCER, 2));
        for count in [0, 1, 3] {
            assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, count)).err(),
                Some(StampRefusal::BlockCount), "count {count}");
        }
        // SetNumRegisters stores the resulting word, and AddRegisters adds to what the game's header holds.
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetNumRegisters(block.packet, 5) }, 0);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchAddRegisters(block.packet, 1) }, 0);
        assert_eq!(get32(block.packet + 12), 6);
        assert!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 6)).is_ok());
        // SetAddress: the table words the title left.
        let moved = Block { table: block.table + 0x40, ..block };
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetAddress(block.packet, moved.table) }, 0);
        assert!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&moved, 6)).is_ok());
        assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&block, 6)).err(), Some(StampRefusal::BlockCount));
    });
}

#[test]
fn hk_title_address_patch_by_another_producer_still_refuses() {
    if !in_hooks_process("hk_title_address_patch_by_another_producer_still_refuses") { return; }
    use crate::hle::libs::agc_cmd as cmd;
    rig(|rig| {
        let cb = rig.cb(0);
        let block = cb.block(rig);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchAddRegisters(block.packet, 1) }, 0);
        // Another job moves the table: the header now holds its words, and it is never filtered out.
        let moved = Block { table: block.table + 0x40, ..block };
        title_job(Some(9));
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetAddress(block.packet, moved.table) }, 0);
        title_job(Some(PRODUCER));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, block.packet, &header_words(&moved, 1)).err(), Some(StampRefusal::SwSecondaryClipWrite));
        assert_eq!(title_life(E, cb.cb, cb.id).unwrap().history, Err(StampRefusal::SharedWriter), "a second producer is on the buffer");
    });
}

// ---------------------------------------------------------------------------
// 7B.44b: indexed patch lookup, every indexed-header form, bounds from the generation

fn indexed_slots(cmd: u64) -> Vec<usize> {
    bucket(cmd >> 16).iter().map(|cell| cell.load(Relaxed))
        .filter(|held| *held != 0 && held >> 12 == cmd >> 16).map(|held| (held & 0xfff) as usize - 1).collect()
}

fn slot_index(cb: &Cb) -> usize { TABLE.get().unwrap().probe(cb.cb).unwrap() }

#[test]
fn hk_patch_lookup_goes_through_the_page_index() {
    if !in_hooks_process("hk_patch_lookup_goes_through_the_page_index") { return; }
    rig(|rig| {
        let a = rig.cb(0);
        let b = rig.cb(1);
        let patches = |cb: &Cb| journal_of(cb).journal.lock().patches.len();
        // The lookup reads one bucket (8 cells), not the 1024 slots.
        WORK.set([0; 6]);
        patch_header(E, a.begin + 0x40, PatchField::Count, [1, 0]);
        let scanned = WORK.get()[Work::Scan as usize];
        assert!((1..=WAYS).contains(&scanned), "scanned {scanned}");
        assert_eq!((patches(&a), patches(&b)), (1, 0));
        // Filled at construct: each live construction is in the bucket of its page, once.
        assert_eq!(indexed_slots(a.begin + 0x40).iter().filter(|&&slot| slot == slot_index(&a)).count(), 1);
        // Two live constructions that both hold the header refuse, found through the index.
        let overlap = rig.base + 0x9000;
        construct(E, overlap, a.begin + 0x20, a.end + 0x20);
        assert!(indexed_slots(a.begin + 0x80).len() >= 2);
        let held = journal_of(&a);
        patch_header(E, a.begin + 0x80, PatchField::Count, [2, 0]);
        assert_eq!(held.check(), Err(StampRefusal::SharedWriter));
        // Retire clears the index: the grown buffer's cells are gone, and a reused slot is indexed once.
        invalidate(E, b.cb);
        assert!(!indexed_slots(b.begin + 0x40).contains(&slot_index(&b)));
        patch_header(E, b.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!(patches(&b), 0);
        let again = rig.cb(1);
        assert_eq!(indexed_slots(again.begin + 0x40).iter().filter(|&&slot| slot == slot_index(&again)).count(), 1);
        patch_header(E, again.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!(patches(&again), 1);
    });
}

#[test]
fn hk_every_indexed_header_form_shares_the_patch_receipt_path() {
    if !in_hooks_process("hk_every_indexed_header_form_shares_the_patch_receipt_path") { return; }
    use crate::hle::libs::agc_cmd as cmd;
    rig(|rig| {
        let cb = rig.cb(0);
        for (opcode, sh) in [(op::LOAD_SH_REG_INDEX, true), (op::LOAD_UCONFIG_REG, false)] {
            let add = |packet: u64, n: u32| unsafe {
                if sh { cmd::sceAgcSetShRegIndirectPatchAddRegisters(packet, n) } else { cmd::sceAgcSetUcRegIndirectPatchAddRegisters(packet, n) }
            };
            let table = rig.base + 0xc800;
            let header = |count| [pm4_hdr(opcode, 3, false), table as u32, (table >> 32) as u32, count];
            let packet = cb.hle(&header(0));
            assert_eq!(add(packet, 3), 0);
            assert_eq!(emit_receipt(E, cb.cb, cb.id, packet, &header(3)).map(|receipt| receipt.words[3]), Ok(3), "{opcode:#x}");
            assert_eq!(emit_receipt(E, cb.cb, cb.id, packet, &header(0)).err(), Some(StampRefusal::BlockCount));
        }
        // A patch by another producer at the address of any other packet refuses even if it left the same words.
        let set = cb.set(CLOSED);
        let words = [pm4_hdr(op::SET_CONTEXT_REG, 2, false), 0x204, CLOSED];
        assert!(emit_receipt(E, cb.cb, cb.id, set, &words).is_ok());
        title_job(Some(9));
        patch_header(E, set, PatchField::Count, [words[2], 0]);
        title_job(Some(PRODUCER));
        assert_eq!(emit_receipt(E, cb.cb, cb.id, set, &words).err(), Some(StampRefusal::SwSecondaryClipWrite));
    });
}

#[test]
fn hk_patch_bounds_come_from_the_generation_not_the_slot() {
    if !in_hooks_process("hk_patch_bounds_come_from_the_generation_not_the_slot") { return; }
    rig(|rig| {
        let a = rig.cb(0);
        // The slot's own bounds are not what decides: the generation's key is.
        slot(a.cb).start.store(0, Relaxed);
        slot(a.cb).end.store(1, Relaxed);
        patch_header(E, a.begin + 0x40, PatchField::Count, [1, 0]);
        assert_eq!(journal_of(&a).journal.lock().patches.len(), 1);
        assert_eq!(journal_of(&a).check(), Ok(()));
        // Outside the generation's key, the header is not inside it.
        patch_header(E, a.end - 8, PatchField::Count, [1, 0]);
        assert_eq!(journal_of(&a).journal.lock().patches.len(), 1);
    });
}

// ---------------------------------------------------------------------------
// 7B.44c: the patch writers read the stamp bit in the gate word they already load, never the epoch when off

#[test]
fn hk_patch_writers_load_no_epoch_while_the_stamp_is_off() {
    if !in_hooks_process("hk_patch_writers_load_no_epoch_while_the_stamp_is_off") { return; }
    use crate::hle::libs::agc_cmd as cmd;
    use crate::gpu::native_pass::{GATE, STAMP_BIT};
    use std::sync::atomic::Ordering::Relaxed;
    let loads = || crate::gpu::native_pass::clip::stamp::EPOCH_LOADS.load(Relaxed);
    rig(|rig| {
        let cb = rig.cb(0);
        let block = cb.block(rig);
        assert_ne!(GATE.load(Relaxed) & STAMP_BIT, 0, "arm sets the bit");
        // Armed: each patch writer loads the epoch once, after the gate said so.
        let before = loads();
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchAddRegisters(block.packet, 1) }, 0);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetNumRegisters(block.packet, 3) }, 0);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetAddress(block.packet, block.table + 0x40) }, 0);
        assert_eq!(loads() - before, 3);
        // Off: the patches still write their words, and not one epoch load is made.
        stop();
        assert_eq!(GATE.load(Relaxed) & STAMP_BIT, 0, "stop clears the bit");
        let before = loads();
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchAddRegisters(block.packet, 1) }, 0);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetNumRegisters(block.packet, 7) }, 0);
        assert_eq!(unsafe { cmd::sceAgcSetCxRegIndirectPatchSetAddress(block.packet, block.table) }, 0);
        assert_eq!(loads(), before, "off is zero: no new epoch load");
        assert_eq!(get32(block.packet + 12), 7);
        // Re-arming sets the bit again, and a zero epoch (not armed) leaves it clear.
        arm(0, true);
        assert_eq!(GATE.load(Relaxed) & STAMP_BIT, 0);
        arm(E, true);
        assert_ne!(GATE.load(Relaxed) & STAMP_BIT, 0);
        // The walk counter does not read the bit.
        assert_eq!(GATE.load(Relaxed) & crate::gpu::native_pass::ACTIVE_WALKS, 0);
    });
}

// ---------------------------------------------------------------------------
// The bind-time read-only credit (7B.51). The pass goes through the production submit (no occurrence seam, the game's
// own call words), where the fold has no record and refuses it, and the record is built and bound afterwards.

/// The state the bind-time credit must leave as it found it.
#[derive(PartialEq, Debug)]
struct Untouched {
    poison: u64,
    phase: u32,
    failure: u32,
    journal: (usize, usize, usize),
    registry: usize,
    fold: (bool, u64, Vec<(u64, u64)>, usize),
    ue: bool,
}

fn untouched(cb: &Cb) -> Untouched {
    let generation = super::record(slot(cb.cb), E).unwrap();
    let journal = generation.journal.lock();
    let fold = FOLD.lock();
    Untouched {
        poison: UNKNOWN_EPOCH.load(Acquire), phase: generation.phase.load(Acquire),
        failure: generation.failure.load(Acquire), journal: (journal.packets.len(), journal.pairs.len(), journal.patches.len()),
        registry: PASS_LIST.lock().len(),
        fold: (fold.unknown, fold.ordinal, fold.writes.ranges.clone(), fold.tail.as_ref().map_or(0, |tail| Arc::as_ptr(tail) as usize)),
        ue: ue::report_epoch(E).unwrap().writes_poisoned(),
    }
}

/// The production flow of one pass: the submit prepared with the game's call words and applied as sequence 1 (the
/// fold refuses the entry: no record yet), then the record of the pass built and the root asked for.
fn submitted(rig: &Rig, cbs: &[&Cb]) -> (Arc<dp::Record>, life::TitleConstruction) {
    fixture::occurrence(false);
    ue::submit::edge_seam(false);
    ue::serial::seam_producer(Some(Some(100)));
    crate::mem::MAP_GEN.store(STREAM.mapping, Release);
    let root = cbs[0];
    let entry = [root.entry()];
    let call = rig.base + 0xd000;
    put64(call, entry[0].0);
    put32(call + 0x80, entry[0].1);
    let prepared = prepare_call(GFX, &entry, ue::serial::GameCall::Array { addrs: call, sizes: call + 0x80, count: 1 });
    apply_walks(1, &prepared, &|_| {});
    let record = build(rig, cbs);
    let life = life::title_construction(E, root.cb, root.begin, root.end, accepted(0)).expect("the root");
    (record, life)
}

fn map_now() -> u64 { MAP_GEN.load(Acquire) }

#[test]
fn rec_bind_credit_gives_the_clip_after_both_commits_and_reach_is_named() {
    if !in_hooks_process("rec_bind_credit_gives_the_clip_after_both_commits_and_reach_is_named") { return; }
    rig(|rig| {
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        // The submit fold named the missing record; the entry is still the construction's first use.
        assert_eq!(row("sw_bind_credit"), Some(0));
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert_eq!(row("sw_bind_credit"), Some(1));
        // Nothing is published: no registry entry is no credit (G1).
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        publish_pass(Arc::clone(&record)).unwrap();
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        // The credit's own commit commits nothing by itself: the registry's entry is still open (G1).
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        assert!(commit_pass(accepted(0)));
        // The submit's own draws are not proven complete (the facts say none is): the reach is named.
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::ShaderWriteUnknown));
        reach::install_all_zero_done(1);
        let proven = life::bind_credit(E, &record, &root).expect("the bind again");
        assert!(proven.commit());
        assert_eq!(proven.at(draw, map_now()), Ok(1));
        // A map generation the caller did not bind under is `mapping`.
        assert_eq!(proven.at(draw, map_now() + 1), Err(StampRefusal::Mapping));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_withdrawals_and_the_registry_refuse_by_name() {
    if !in_hooks_process("rec_bind_credit_withdrawals_and_the_registry_refuse_by_name") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        // Another record of the same accepted entry is not the registry's: refused, the commit notwithstanding.
        let other = build(rig, &[&cb]);
        let wrong = life::bind_credit(E, &other, &root).expect("the bind");
        assert!(wrong.commit());
        assert_eq!(wrong.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        // The owner's own withdrawal wins at the next draw, whatever else is committed.
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        credit.withdraw(StampRefusal::BlockWindow);
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::BlockWindow));
        // The registry's withdrawal wins too.
        let again = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(again.commit());
        assert_eq!(again.at(draw, map_now()), Ok(1));
        retire_pass(accepted(0), Some(StampRefusal::PairUnreceipted));
        assert_eq!(again.at(draw, map_now()), Err(StampRefusal::PairUnreceipted));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_replaced_buffer_after_the_commit_is_grown() {
    if !in_hooks_process("rec_bind_credit_replaced_buffer_after_the_commit_is_grown") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        publish_lifecycle(E, cb.cb, cb.id + 1, cb.begin..cb.end);
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::Grown));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_names_the_state_of_the_root_and_of_every_child() {
    if !in_hooks_process("rec_bind_credit_names_the_state_of_the_root_and_of_every_child") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let child = rig.cb(1);
        child.set(CLOSED);
        let cb = rig.cb(0);
        cb.open(rig);
        cb.jump(&child, false);
        let draw = cb.draw();
        let (record, root) = submitted(rig, &[&cb, &child]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        // G3: the child's own state, not only its id: a sticky failure names itself.
        super::record(slot(child.cb), E).unwrap().fail(StampRefusal::HookCapture);
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::HookCapture));
        // The bind refuses the same way: a child that failed is not provable.
        let sibling = life::bind_credit(E, &record, &root);
        assert_eq!(sibling.err(), Some(StampRefusal::HookCapture));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_refuses_the_epochs_unknown_writes_and_the_folds_writes() {
    if !in_hooks_process("rec_bind_credit_refuses_the_epochs_unknown_writes_and_the_folds_writes") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        // A write the fold ran into the words the pass read: `memory_write`, and the fold is left as it was.
        FOLD.lock().writes.add(&(cb.begin..cb.begin + 4));
        assert_eq!(life::bind_credit(E, &record, &root).err(), Some(StampRefusal::MemoryWrite));
        FOLD.lock().writes = Writes::new();
        FOLD.lock().unknown = true;
        assert_eq!(life::bind_credit(E, &record, &root).err(), Some(StampRefusal::WritesUnknown));
        FOLD.lock().unknown = false;
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        // The epoch's writes become unknown after the bind: the next draw refuses.
        unknown_writes(E);
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::WritesUnknown));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_asks_ues_credit_check_over_the_record() {
    if !in_hooks_process("rec_bind_credit_asks_ues_credit_check_over_the_record") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        VETO_FIRST.set(true);
        let (cb, first) = simple(rig, 0, CLOSED);
        let second = cb.draw();
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        // The first draw's own writes were refused, so every later draw carries the record's issue veto: it is UE's,
        // and nothing else here (the facts prove every earlier draw writes nothing) says so.
        assert_eq!(credit.at(first, map_now()), Ok(1));
        assert_eq!(credit.at(second, map_now()), Err(StampRefusal::ShaderWriteUnknown));
        VETO_FIRST.set(false);
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_writes_nothing_of_the_stamps_state() {
    if !in_hooks_process("rec_bind_credit_writes_nothing_of_the_stamps_state") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        let before = untouched(&cb);
        assert_eq!(before.poison, 0);
        // A bind, the owner's commit and every refusal path of a draw leave it all as it was.
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        assert_eq!(credit.at(draw, map_now() + 1), Err(StampRefusal::Mapping));
        assert_eq!(untouched(&cb), before);
        // A busy slot: `writes_unknown` by name, and the epoch is not poisoned for it (a write-mode `record` would).
        {
            let held = slot(cb.cb).sw.lock();
            assert_eq!(life::bind_credit(E, &record, &root).err(), Some(StampRefusal::WritesUnknown));
            drop(held);
        }
        assert_eq!(UNKNOWN_EPOCH.load(Acquire), 0);
        // An unsealed child (a bind must not seal it) and a busy registry: refused, nothing written.
        {
            let held = PASS_LIST.lock();
            assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::WritesUnknown));
            drop(held);
        }
        assert_eq!(untouched(&cb), before);
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_credit_off_is_unapplied_and_does_no_work() {
    if !in_hooks_process("rec_bind_credit_off_is_unapplied_and_does_no_work") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        stop();
        WORK.set([0; 6]);
        assert_eq!(life::bind_credit(E, &record, &root).err(), Some(StampRefusal::Unapplied));
        assert_eq!(WORK.get(), [0; 6]);
        ue::serial::seam_producer(None);
    });
}

// ---------------------------------------------------------------------------
// The bind's game order (7B.51b). The step the entry kept at prepare is the only receipt the bind may use, and the
// call's first entry is ordered against the queue's tail as it stood before the submission.

/// The production prologue of `submitted`, for the tests that submit several calls.
fn production() {
    fixture::occurrence(false);
    ue::submit::edge_seam(false);
    ue::serial::seam_producer(Some(Some(100)));
    crate::mem::MAP_GEN.store(STREAM.mapping, Release);
    ue::serial::switch();
}

/// The words of submit call `slot` over `cbs` (as the game wrote them): the base of the array and its sizes.
fn call_words(rig: &Rig, slot: u64, cbs: &[&Cb]) -> ue::serial::GameCall {
    let call = rig.base + 0xd000 + slot * 0x100;
    for (k, cb) in cbs.iter().enumerate() {
        let entry = cb.entry();
        put64(call + 8 * k as u64, entry.0);
        put32(call + 0x80 + 4 * k as u64, entry.1);
    }
    ue::serial::GameCall::Array { addrs: call, sizes: call + 0x80, count: cbs.len() as u32 }
}

/// Submit call `slot` over `cbs`, prepared with its words: it takes its place in the thread's chain.
fn call_of(rig: &Rig, slot: u64, cbs: &[&Cb]) -> Prepared {
    let entries: Vec<(u64, u32)> = cbs.iter().map(|cb| cb.entry()).collect();
    prepare_call(GFX, &entries, call_words(rig, slot, cbs))
}

/// The record of the pass over `cb`, as entry `entry` of the call applied as `sequence`, and the root asked for.
fn bound_as(rig: &Rig, cb: &Cb, sequence: u64, entry: u32) -> (Arc<dp::Record>, life::TitleConstruction) {
    fixture::SUBMISSION.set(sequence);
    let record = build_with(rig, &[cb], entry, false, |_| {});
    let root = life::title_construction(E, cb.cb, cb.begin, cb.end, accepted(entry)).expect("the root");
    (record, root)
}

fn bind(record: &Arc<dp::Record>, root: &life::TitleConstruction) -> Option<StampRefusal> {
    life::bind_credit(E, record, root).err()
}

#[test]
fn rec_bind_kept_step_none_refuses_unread_and_never_reads_the_threads_receipt() {
    if !in_hooks_process("rec_bind_kept_step_none_refuses_unread_and_never_reads_the_threads_receipt") { return; }
    rig(|rig| {
        let (cb, _) = simple(rig, 0, CLOSED);
        production();
        // The call's words were not read (`GameCall::None`): the entry kept no step.
        let prepared = prepare_call(GFX, &[cb.entry()], ue::serial::GameCall::None);
        apply_walks(1, &prepared, &|_| {});
        let (record, root) = bound_as(rig, &cb, 1, 0);
        // Another call's valid receipt for this very entry is on the thread while the bind runs.
        let built = ue::serial::build(E, call_words(rig, 1, &[&cb]), &[cb.entry()]);
        assert!(built.is_ok());
        assert_eq!(row("ue_serial_unread"), Some(0));
        assert_eq!(ue::serial::with_receipt(&built, || bind(&record, &root)), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_serial_unread"), Some(1), "the refusal is UE's own name, from the kept step");
        // And with nothing on the thread: the same name.
        assert_eq!(bind(&record, &root), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_serial_unread"), Some(2));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_in_order_calls_bind_and_a_sequence_gap_refuses_by_its_name() {
    if !in_hooks_process("rec_bind_in_order_calls_bind_and_a_sequence_gap_refuses_by_its_name") { return; }
    rig(|rig| {
        let (a, _) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        production();
        let (first, second) = (call_of(rig, 0, &[&a]), call_of(rig, 1, &[&b]));
        // The queue ran call 1, then the call after it as sequence 3: the engine enqueued one in between.
        apply_walks(1, &first, &|_| {});
        apply_walks(3, &second, &|_| {});
        let (record, root) = bound_as(rig, &a, 1, 0);
        assert_eq!(bind(&record, &root), None, "the first call is the start of the queue");
        let (record, root) = bound_as(rig, &b, 3, 0);
        assert_eq!(bind(&record, &root), Some(StampRefusal::SequenceGap));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_the_next_sequence_is_the_in_order_call() {
    if !in_hooks_process("rec_bind_the_next_sequence_is_the_in_order_call") { return; }
    rig(|rig| {
        let (a, _) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        production();
        let (first, second) = (call_of(rig, 0, &[&a]), call_of(rig, 1, &[&b]));
        apply_walks(1, &first, &|_| {});
        apply_walks(2, &second, &|_| {});
        let (record, root) = bound_as(rig, &b, 2, 0);
        assert_eq!(bind(&record, &root), None);
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_a_tail_mismatch_is_serial_crossed() {
    if !in_hooks_process("rec_bind_a_tail_mismatch_is_serial_crossed") { return; }
    rig(|rig| {
        let (a, _) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        let (c, _) = simple(rig, 2, CLOSED);
        production();
        let (first, _skipped, third) = (call_of(rig, 0, &[&a]), call_of(rig, 1, &[&b]), call_of(rig, 2, &[&c]));
        // The game made the call of `b` between them, and the queue never ran it: the third names `b` as before it.
        apply_walks(1, &first, &|_| {});
        apply_walks(2, &third, &|_| {});
        let (record, root) = bound_as(rig, &c, 2, 0);
        assert_eq!(row("ue_serial_crossed"), Some(0));
        assert_eq!(bind(&record, &root), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_serial_crossed"), Some(1));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_a_broken_call_pred_has_no_edge() {
    if !in_hooks_process("rec_bind_a_broken_call_pred_has_no_edge") { return; }
    rig(|rig| {
        let (a, _) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        production();
        let first = call_of(rig, 0, &[&a]);
        // A fiber switch ends the chain: the next call names no predecessor, yet the queue ran something before it.
        ue::serial::switch();
        let second = call_of(rig, 1, &[&b]);
        apply_walks(1, &first, &|_| {});
        apply_walks(2, &second, &|_| {});
        let (record, root) = bound_as(rig, &b, 2, 0);
        assert_eq!(row("ue_serial_no_edge"), Some(0));
        assert_eq!(bind(&record, &root), Some(StampRefusal::UnmappedEntry));
        assert_eq!(row("ue_serial_no_edge"), Some(1));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_an_entry_past_the_first_takes_its_in_call_predecessor() {
    if !in_hooks_process("rec_bind_an_entry_past_the_first_takes_its_in_call_predecessor") { return; }
    rig(|rig| {
        let (a, _) = simple(rig, 0, CLOSED);
        let (b, _) = simple(rig, 1, CLOSED);
        let (d, _) = simple(rig, 2, CLOSED);
        production();
        // A call the queue never ran comes first in the chain, so the two-entry call's first entry is out of order.
        let _decoy = call_of(rig, 0, &[&d]);
        let pair = call_of(rig, 1, &[&a, &b]);
        apply_walks(1, &pair, &|_| {});
        let (record, root) = bound_as(rig, &a, 1, 0);
        assert_eq!(bind(&record, &root), Some(StampRefusal::UnmappedEntry), "entry 0 is ordered against the tail");
        assert_eq!(row("ue_serial_crossed"), Some(1));
        // Entry 1 follows entry 0 of its own call, which the game names: no tail is asked.
        let (record, root) = bound_as(rig, &b, 1, 1);
        assert_eq!(bind(&record, &root), None);
        assert_eq!(row("ue_serial_crossed"), Some(1));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_bind_a_draw_before_the_passes_own_first_clip_write_is_unseeded() {
    if !in_hooks_process("rec_bind_a_draw_before_the_passes_own_first_clip_write_is_unseeded") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let cb = rig.cb(0);
        cb.open(rig);
        let before = cb.draw();
        cb.set(CLOSED);
        let after = cb.draw();
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        assert!(commit_pass(accepted(0)));
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        // The record starts from nothing: no word of the title's earlier passes is carried in.
        assert_eq!(credit.at(before, map_now()), Err(StampRefusal::Unseeded));
        assert_eq!(credit.at(after, map_now()), Ok(1));
        ue::serial::seam_producer(None);
    });
}

// ---------------------------------------------------------------------------
// The pre-commit credit check (7B.55): `BindCredit::precheck` is `at` before the owner's `commit_pass`. Same body, the
// non-final gates; its Ok is never credit.

#[test]
fn rec_precheck_is_ok_before_the_commit_while_at_is_pass_uncommitted() {
    if !in_hooks_process("rec_precheck_is_ok_before_the_commit_while_at_is_pass_uncommitted") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        // UE is armed: its credit check runs with the registry's use of the pass.
        assert!(ue::active(E));
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        // Nothing is published: no registry entry is no check at all.
        assert_eq!(credit.precheck(draw, map_now()).err(), Some(StampRefusal::PassUncommitted));
        publish_pass(Arc::clone(&record)).unwrap();
        let before = untouched(&cb);
        let provisional = credit.precheck(draw, map_now()).expect("the entry exists and its gates are open");
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        // A precheck then an `at` before `commit_pass`: still uncommitted, whatever the credit's own gate says.
        assert!(credit.commit());
        assert!(credit.precheck(draw, map_now()).is_ok());
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::PassUncommitted));
        // The precheck writes nothing of the stamp's state, and the epoch's map generation is still named.
        assert_eq!(untouched(&cb), before);
        assert_eq!(credit.precheck(draw, map_now() + 1).err(), Some(StampRefusal::Mapping));
        // After the commit `at` runs in full, and the precheck's bits are what it gave.
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit.at(draw, map_now()), Ok(1));
        assert!(provisional.agrees(1));
        assert!(!provisional.agrees(0));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_names_what_the_registry_and_the_credit_refuse() {
    if !in_hooks_process("rec_precheck_names_what_the_registry_and_the_credit_refuse") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        // Another record of the same accepted entry is not the registry's.
        let other = build(rig, &[&cb]);
        let wrong = life::bind_credit(E, &other, &root).expect("the bind");
        assert_eq!(wrong.precheck(draw, map_now()).err(), Some(StampRefusal::PassUncommitted));
        // A busy registry is `writes_unknown`: a try-lock, no wait.
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        {
            let _busy = PASS_LIST.lock();
            assert_eq!(credit.precheck(draw, map_now()).err(), Some(StampRefusal::WritesUnknown));
        }
        assert!(credit.precheck(draw, map_now()).is_ok());
        // The owner's withdrawal refuses by its name, before any commit.
        credit.withdraw(StampRefusal::BlockWindow);
        assert_eq!(credit.precheck(draw, map_now()).err(), Some(StampRefusal::BlockWindow));
        // The registry's withdrawal (a refused pass) too, and the first reason stays.
        let again = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(again.precheck(draw, map_now()).is_ok());
        retire_pass(accepted(0), Some(StampRefusal::PairUnreceipted));
        assert_eq!(again.precheck(draw, map_now()).err(), Some(StampRefusal::PairUnreceipted));
        assert_eq!(again.at(draw, map_now()), Err(StampRefusal::PairUnreceipted));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_a_replaced_buffer_is_grown() {
    if !in_hooks_process("rec_precheck_a_replaced_buffer_is_grown") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        publish_pass(Arc::clone(&record)).unwrap();
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.precheck(draw, map_now()).is_ok());
        publish_lifecycle(E, cb.cb, cb.id + 1, cb.begin..cb.end);
        assert_eq!(credit.precheck(draw, map_now()).err(), Some(StampRefusal::Grown));
        // The commit of a replaced pass is refused and withdraws it: `at` has the same name.
        assert!(!commit_pass(accepted(0)));
        assert_eq!(credit.at(draw, map_now()), Err(StampRefusal::Grown));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_shares_the_bodys_breaks_with_at() {
    if !in_hooks_process("rec_precheck_shares_the_bodys_breaks_with_at") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        VETO_FIRST.set(true);
        let child = rig.cb(1);
        child.set(CLOSED);
        let cb = rig.cb(0);
        cb.open(rig);
        cb.jump(&child, false);
        let first = cb.draw();
        let second = cb.draw();
        let (record, root) = submitted(rig, &[&cb, &child]);
        publish_pass(Arc::clone(&record)).unwrap();
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        assert!(credit.commit());
        // UE's issue veto of the record reaches the precheck as it does `at` (the first draw's writes were refused).
        assert!(credit.precheck(first, map_now()).is_ok());
        assert_eq!(credit.precheck(second, map_now()).err(), Some(StampRefusal::ShaderWriteUnknown));
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit.at(first, map_now()), Ok(1));
        assert_eq!(credit.at(second, map_now()), Err(StampRefusal::ShaderWriteUnknown));
        VETO_FIRST.set(false);
        // A child that failed is the same name in both (G3).
        super::record(slot(child.cb), E).unwrap().fail(StampRefusal::HookCapture);
        assert_eq!(credit.precheck(first, map_now()).err(), Some(StampRefusal::HookCapture));
        assert_eq!(credit.at(first, map_now()), Err(StampRefusal::HookCapture));
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_off_is_unapplied_and_does_no_work() {
    if !in_hooks_process("rec_precheck_off_is_unapplied_and_does_no_work") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (cb, draw) = simple(rig, 0, CLOSED);
        let (record, root) = submitted(rig, &[&cb]);
        let credit = life::bind_credit(E, &record, &root).expect("the bind");
        stop();
        WORK.set([0; 6]);
        assert_eq!(credit.precheck(draw, map_now()).err(), Some(StampRefusal::Unapplied));
        assert_eq!(WORK.get(), [0; 6]);
        ue::serial::seam_producer(None);
    });
}

// ---------------------------------------------------------------------------
// L2 (7B.55): the children the root's fold sealed ran through the root's entry, so each one's first use is the root's
// apply, unwon. A later direct submission of a child is no first use.

#[test]
fn rec_a_sealed_child_is_used_by_the_roots_apply_and_a_direct_submit_is_resubmitted() {
    if !in_hooks_process("rec_a_sealed_child_is_used_by_the_roots_apply_and_a_direct_submit_is_resubmitted") { return; }
    rig(|rig| {
        let child = rig.cb(1);
        child.set(CLOSED);
        child.draw();
        let cb = rig.cb(0);
        cb.open(rig);
        cb.jump(&child, false);
        cb.draw();
        let (_record, root) = submitted(rig, &[&cb, &child]);
        // The root's apply noted the child's first use, unwon, over the child's own words.
        let held = super::record(slot(child.cb), E).unwrap();
        let first = held.first.get().expect("the child's first use is the root's apply");
        assert_eq!((first.submission, first.entry, first.won, first.span.clone()), (1, 0, false, child.span()));
        // The child is a sealed child of this pass (`title_child`), and no first use of any pass of its own.
        assert!(life::title_child(E, child.begin, ((child.cursor() - child.begin) / 4) as u32, &root).is_ok());
        // The child is submitted directly later: it wins its own claim, but that is no first use.
        let direct = prepare_call(GFX, &[child.entry()], ue::serial::GameCall::None);
        apply_walks(2, &direct, &|_| {});
        fixture::SUBMISSION.set(2);
        assert_eq!(life::title_construction(E, child.cb, child.begin, child.end, accepted(0)).err(), Some(StampRefusal::Resubmitted));
        fixture::SUBMISSION.set(1);
        ue::serial::seam_producer(None);
    });
}

// ---------------------------------------------------------------------------
// The precheck peeks (7B.55b): the non-final reach asks `WriteFacts::peek`, never `fill`, so the facts source changes
// nothing. A pending key defers (never proven), an unknown one refuses, and only `at` (which asks `fill`) settles it.

/// A facts source that records how it is asked. Unconfirmed: `peek` says Pending and `fill` has no facts yet.
struct Recording {
    confirmed: AtomicBool,
    fills: AtomicU32,
    peeks: AtomicU32,
}

impl Recording {
    fn install(confirmed: bool) -> Arc<Recording> {
        let source = Arc::new(Recording { confirmed: AtomicBool::new(confirmed), fills: AtomicU32::new(0), peeks: AtomicU32::new(0) });
        reach::install(Some(Arc::clone(&source) as Arc<dyn reach::WriteFacts>));
        source
    }
    fn counts(&self) -> (u32, u32) { (self.fills.load(Relaxed), self.peeks.load(Relaxed)) }
}

impl reach::WriteFacts for Recording {
    fn epoch(&self) -> u64 { 0 }
    fn fill(&self, _: &reach::DrawKey, _: u64, out: &mut reach::DrawWrites) -> bool {
        self.fills.fetch_add(1, Relaxed);
        let known = self.confirmed.load(Relaxed);
        if known { *out = reach::DrawWrites { no_address_stores: true, ..Default::default() }; }
        known
    }
    fn peek(&self, _: &reach::DrawKey, _: u64, out: &mut reach::DrawWrites) -> reach::Peek {
        self.peeks.fetch_add(1, Relaxed);
        if !self.confirmed.load(Relaxed) { return reach::Peek::Pending; }
        *out = reach::DrawWrites { no_address_stores: true, ..Default::default() };
        reach::Peek::Facts
    }
    fn complete_through(&self, _: u32) -> u64 { 1 }
}

/// A source with no `peek` of its own (the trait's default): every key is unknown to a precheck.
struct NoPeek;

impl reach::WriteFacts for NoPeek {
    fn epoch(&self) -> u64 { 0 }
    fn fill(&self, _: &reach::DrawKey, _: u64, out: &mut reach::DrawWrites) -> bool {
        *out = reach::DrawWrites { no_address_stores: true, ..Default::default() };
        true
    }
    fn complete_through(&self, _: u32) -> u64 { 1 }
}

/// A pass of two draws (the second has the first before it), published and bound, its own gate committed.
fn two_draws(rig: &Rig) -> (life::BindCredit, u64, u64) {
    let cb = rig.cb(0);
    cb.open(rig);
    cb.set(CLOSED);
    let first = cb.draw();
    let second = cb.draw();
    let (record, root) = submitted(rig, &[&cb]);
    publish_pass(Arc::clone(&record)).unwrap();
    let credit = life::bind_credit(E, &record, &root).expect("the bind");
    assert!(credit.commit());
    (credit, first, second)
}

#[test]
fn rec_precheck_peeks_never_fills_and_a_pending_key_defers_but_is_never_credit() {
    if !in_hooks_process("rec_precheck_peeks_never_fills_and_a_pending_key_defers_but_is_never_credit") { return; }
    rig(|rig| {
        let source = Recording::install(false);
        let (credit, first, second) = two_draws(rig);
        // No earlier draw, no key: nothing to defer. The second draw has the first before it, whose facts are pending.
        assert_eq!(credit.precheck(first, map_now()).map(|p| p.deferred()), Ok(false));
        assert_eq!(source.counts(), (0, 0));
        assert_eq!(credit.precheck(second, map_now()).map(|p| p.deferred()), Ok(true), "Q2-1: a deferral, not a refusal");
        let (fills, peeks) = source.counts();
        assert_eq!(fills, 0, "Q3: the precheck never calls fill");
        assert!(peeks > 0, "Q3: it peeks");
        // `at` before the facts are confirmed: the final lookup asks `fill`, which has none yet.
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit.at(second, map_now()), Err(StampRefusal::ShaderWriteUnknown), "Q2-1: a deferral is never credit");
        assert_eq!(source.fills.load(Relaxed), 1, "`at` is the one that asks fill");
        // Confirmed: the precheck no longer defers, and `at` gives the bits; a precheck still never fills.
        source.confirmed.store(true, Relaxed);
        let fills = source.fills.load(Relaxed);
        assert_eq!(credit.precheck(second, map_now()).map(|p| (p.deferred(), p.agrees(1))), Ok((false, true)));
        assert_eq!(source.fills.load(Relaxed), fills);
        assert_eq!(credit.at(second, map_now()), Ok(1));
        assert_eq!(source.fills.load(Relaxed), fills + 1);
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_with_the_default_peek_refuses_and_at_is_unchanged() {
    if !in_hooks_process("rec_precheck_with_the_default_peek_refuses_and_at_is_unchanged") { return; }
    rig(|rig| {
        reach::install(Some(Arc::new(NoPeek)));
        let (credit, first, second) = two_draws(rig);
        assert_eq!(credit.precheck(first, map_now()).map(|p| p.deferred()), Ok(false));
        assert_eq!(credit.precheck(second, map_now()).err(), Some(StampRefusal::ShaderWriteUnknown), "Q2-2");
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit.at(second, map_now()), Ok(1), "`at` asks fill, as before");
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_a_busy_live_unlisted_list_is_unknown_never_a_wait() {
    if !in_hooks_process("rec_a_busy_live_unlisted_list_is_unknown_never_a_wait") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (credit, first, second) = two_draws(rig);
        assert!(commit_pass(accepted(0)));
        assert_eq!(credit.at(second, map_now()), Ok(1));
        {
            let _writer = LIVE_UNLISTED.write();
            assert_eq!(credit.at(first, map_now()), Err(StampRefusal::ShaderWriteUnknown));
            assert_eq!(credit.at(second, map_now()), Err(StampRefusal::ShaderWriteUnknown));
            assert_eq!(credit.precheck(second, map_now()).err(), Some(StampRefusal::ShaderWriteUnknown));
        }
        assert_eq!(credit.at(second, map_now()), Ok(1));
        ue::serial::seam_producer(None);
    });
}

// ---------------------------------------------------------------------------
// N2 (7B.55c): a precheck moves only its own counters. The rows of the draw lookups and the reach count `at` and the
// walk's use exactly as before.

/// Every `key=value` of the row.
fn row_pairs() -> Vec<(String, String)> {
    let mut out = String::new();
    render(&mut out, "K2", Some(6), E, 1);
    out.split_whitespace().filter_map(|word| word.split_once('=')).map(|(key, value)| (key.to_string(), value.to_string())).collect()
}

/// The row without the precheck's own counters.
fn scored() -> Vec<(String, String)> {
    row_pairs().into_iter().filter(|(key, _)| !key.starts_with("precheck_")).collect()
}

#[test]
fn rec_precheck_moves_only_its_own_counters() {
    if !in_hooks_process("rec_precheck_moves_only_its_own_counters") { return; }
    rig(|rig| {
        let source = Recording::install(true);
        let (credit, _first, second) = two_draws(rig);
        let before = scored();
        let counted = |name: &str| row(name).expect("a row key");
        assert_eq!((counted("precheck_calls"), counted("precheck_deferred"), counted("precheck_refused")), (0, 0, 0));
        // A precheck that does the reach lookup and the reread of the walk's words: no existing key moves.
        assert!(credit.precheck(second, map_now()).is_ok());
        assert!(source.counts().1 > 0, "the reach was asked");
        assert_eq!(scored(), before);
        // A refused one and a deferred one, the same.
        assert_eq!(credit.precheck(second, map_now() + 1).err(), Some(StampRefusal::Mapping));
        source.confirmed.store(false, Relaxed);
        assert_eq!(credit.precheck(second, map_now()).map(|p| p.deferred()), Ok(true));
        assert_eq!(scored(), before);
        assert_eq!((counted("precheck_calls"), counted("precheck_deferred"), counted("precheck_refused")), (3, 1, 1));
        // The final use counts in the rows as it does today.
        source.confirmed.store(true, Relaxed);
        assert!(commit_pass(accepted(0)));
        let (lookups, reach) = (counted("draw_lookups"), counted("shader_reach_lookups"));
        assert_eq!(credit.at(second, map_now()), Ok(1));
        assert_eq!(counted("draw_lookups"), lookups + 1);
        assert!(counted("shader_reach_lookups") > reach);
        assert_eq!(counted("precheck_calls"), 3, "`at` is no precheck");
        ue::serial::seam_producer(None);
    });
}

#[test]
fn rec_precheck_off_counts_nothing() {
    if !in_hooks_process("rec_precheck_off_counts_nothing") { return; }
    rig(|rig| {
        reach::install_all_zero_done(1);
        let (credit, _first, second) = two_draws(rig);
        stop();
        assert_eq!(credit.precheck(second, map_now()).err(), Some(StampRefusal::Unapplied));
        assert_eq!(row("precheck_calls"), Some(0));
        ue::serial::seam_producer(None);
    });
}
