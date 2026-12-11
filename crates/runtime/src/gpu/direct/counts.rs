//! Recorder-local tallies. Reports read the drained counters off the frame.

use std::cell::Cell;
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::derive::ProgramShape;
use super::record::{DEFAULTS, DefaultRow, DefaultSource, Family, NotOwned};

static STORE_LOOKUPS: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    static TEST_STORE_LOOKUPS: Cell<u64> = const { Cell::new(0) };
}

#[cfg(test)]
pub(super) fn test_thread_store_lookups() -> u64 { TEST_STORE_LOOKUPS.get() }

pub(super) fn note_store_lookup() {
    STORE_LOOKUPS.fetch_add(1, Relaxed);
    #[cfg(test)]
    TEST_STORE_LOOKUPS.set(TEST_STORE_LOOKUPS.get() + 1);
}

pub(super) fn store_lookups() -> u64 { STORE_LOOKUPS.load(Relaxed) }

// D1_KEYS (SPEC-D1-ITEMS item 1): lookups keyed by a shader, pipeline, program shape or store id, made while a
// native part is open. The scope is the recorder thread's own, so no atomic is written on the lookup path.
pub(in crate::gpu) mod key {
    pub const SHADER_CACHE: usize = 0;
    pub const STORE_CACHED: usize = 1;
    pub const STORE_ID: usize = 2;
    pub const STORE_PAIR: usize = 3;
    pub const SHADER_ADDRESS: usize = 4;
    pub const PROGRAM_SHAPE: usize = 5;
    /// The old core's lookup entries (counted only while `D1_KEYS_ARMED`).
    pub const LEGACY: usize = 6;
    pub const GROUPS: usize = 7;
    pub const NAMES: [&str; GROUPS] = ["shader_cache", "store_cached", "store_id", "store_pair", "shader_address", "program_shape", "legacy"];
}

/// Set by `arm_window` for a D1 window (N, U, F) and cleared when the window ends: the one flag the old
/// core's lookup entries read.
pub(in crate::gpu) static D1_KEYS_ARMED: AtomicBool = AtomicBool::new(false);

/// Tests that arm or disarm `D1_KEYS_ARMED` hold this, so none sees another's window.
#[cfg(test)]
pub(in crate::gpu) use crate::mem::test_state::ARM as ARM_TEST;

thread_local! {
    static KEY_SCOPE: Cell<u32> = const { Cell::new(0) };
    static KEY_LOOKUPS: Cell<[u64; key::GROUPS]> = const { Cell::new([0; key::GROUPS]) };
    static NATIVE_SCOPES: Cell<u64> = const { Cell::new(0) };
}

/// A native scope: `issue_native` and the skipped-draw close. Lookups made inside it are counted.
pub(in crate::gpu) struct KeyScope;

impl KeyScope {
    #[inline]
    pub(in crate::gpu) fn enter() -> Self {
        KEY_SCOPE.set(KEY_SCOPE.get() + 1);
        Self
    }
}

impl Drop for KeyScope {
    #[inline]
    fn drop(&mut self) { KEY_SCOPE.set(KEY_SCOPE.get() - 1); }
}

/// One lookup of `group`, counted only inside a native scope.
#[inline]
pub(in crate::gpu) fn note_key(group: usize) {
    if KEY_SCOPE.get() == 0 { return; }
    let mut cells = KEY_LOOKUPS.get();
    cells[group] += 1;
    KEY_LOOKUPS.set(cells);
}

/// The old core's lookup entry: counted only in a D1 window and only inside a native scope. Off, this is one
/// Relaxed load and a branch that is not taken.
#[inline]
pub(in crate::gpu) fn legacy_key() {
    if D1_KEYS_ARMED.load(Relaxed) && KEY_SCOPE.get() != 0 { note_key(key::LEGACY); }
}

thread_local! {
    static CLAIM_WITNESS: Cell<[u64; 2]> = const { Cell::new([0; 2]) };
}

/// A live register the native part's claim read as a refusing witness (C2W.27): one read, and one difference when `same` is false.
/// The claim runs on the recorder's thread, which drains the cells after it (`take_claim_witness`).
#[inline]
pub(in crate::gpu) fn note_claim_witness(same: bool) {
    let [reads, differs] = CLAIM_WITNESS.get();
    CLAIM_WITNESS.set([reads + 1, differs + u64::from(!same)]);
}

/// This thread's claim witness reads and differences, drained.
pub(in crate::gpu) fn take_claim_witness() -> [u64; 2] { CLAIM_WITNESS.take() }

/// A native scope ended with the member issued.
pub(in crate::gpu) fn note_native_scope() { NATIVE_SCOPES.set(NATIVE_SCOPES.get() + 1); }

/// This thread's key lookups and issued native scopes, drained.
pub(in crate::gpu) fn take_keys() -> ([u64; key::GROUPS], u64) { (KEY_LOOKUPS.take(), NATIVE_SCOPES.take()) }

pub(in crate::gpu) fn arm_keys(armed: bool) { D1_KEYS_ARMED.store(armed, Relaxed); }

// C2_WORDS_CMP, old side (SPEC-C2-WORDS-CMP section 2; C2W.28). The draw hook (`exec/draw.rs`, after the stage loop)
// copies the in-scope words of each stage's SGPR block: user words `0..user_count`, the scalar-load words, and the
// two code base words. Nothing is printed here; the native part compares against these tables.
/// Set by `arm_window` for a window armed with `words_cmp` and cleared when it ends: the one flag the draw hook reads.
/// Off, the hook costs one not-taken branch (and no load at all outside a lowering window).
pub(in crate::gpu) static WORDS_CMP_ARMED: AtomicBool = AtomicBool::new(false);

pub(in crate::gpu) mod words_cmp {
    use super::*;
    use parking_lot::Mutex;
    use std::sync::OnceLock;

    /// In-scope words kept for a stage (user words, load words and the code base pair). A larger block is `block_missing`.
    pub const WORDS: usize = 128;
    /// Scalar loads kept for a stage's layout.
    pub const LOADS: usize = 24;
    /// Members kept in a recorder's ring. The native part reads a member's block at the same draw, so the ring only has to
    /// outlast one member.
    pub const MEMBERS: usize = 256;
    /// Recorder tables (one for each recording thread). A thread past the pool counts `no_table`.
    pub const TABLES: usize = 16;
    /// Dwords of user data at the start of a stage's SGPR block (`rdna::translate::SGPR_DATA_USER`).
    pub const USER: usize = 32;

    /// A member: (slot, serial, member, epoch) of `Lower.draw_hint`.
    pub type Key = (usize, u64, usize, u64);

    pub const ABSENT: u8 = 0;
    pub const RECORDED: u8 = 1;
    pub const MISSING: u8 = 2;

    /// What the hook hands over for one stage.
    pub struct View<'a> {
        pub user_count: usize,
        pub load_dwords: [u32; LOADS],
        pub loads: usize,
        pub code_base: usize,
        /// The stage's whole SGPR data block (`Prepared::sgpr_data`).
        pub data: &'a [u32],
        /// The stage is in `sw_hits` (`tune gpu_stage_words`): the GPU copies its load words after the draw.
        pub gpu_words: bool,
    }

    /// One stage of a recorded member: its layout and its in-scope words in block order.
    #[derive(Clone, Copy)]
    pub struct Stage {
        pub state: u8,
        pub gpu_words: bool,
        pub user_count: u8,
        pub loads: u8,
        /// Each load's (offset, width) in the block.
        pub load_at: [(u16, u16); LOADS],
        pub code_base: u16,
        pub len: u16,
        pub words: [u32; WORDS],
    }

    impl Stage {
        const EMPTY: Stage = Stage { state: ABSENT, gpu_words: false, user_count: 0, loads: 0, load_at: [(0, 0); LOADS], code_base: 0, len: 0, words: [0; WORDS] };
        /// The words recorded: user words, then each load's, then the code base pair.
        pub fn words(&self) -> &[u32] { &self.words[..self.len as usize] }
    }

    #[derive(Clone, Copy)]
    pub struct Entry {
        pub key: Key,
        pub stages: [Stage; 2],
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Totals {
        pub members: u64,
        pub stages: u64,
        pub absent_stages: u64,
        pub block_missing: u64,
        pub gpu_stage_words: u64,
        pub no_hint: u64,
        pub no_table: u64,
    }

    struct Table {
        next: u64,
        counts: Totals,
        entries: Vec<Entry>,
    }

    struct Pool {
        tables: Vec<Mutex<Table>>,
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(0);
    static GENERATION: AtomicU64 = AtomicU64::new(0);
    static NO_HINT: AtomicU64 = AtomicU64::new(0);
    static NO_TABLE: AtomicU64 = AtomicU64::new(0);

    thread_local! {
        /// (arming generation, table index) of this thread's claim.
        static CLAIM: Cell<(u64, usize)> = const { Cell::new((0, usize::MAX)) };
    }

    /// Arm (allocating the pool once, here and never on the draw path) or disarm. Called by `arm_window` before the epoch
    /// store, and by reset and report.
    pub fn arm(armed: bool) {
        if !armed {
            WORDS_CMP_ARMED.store(false, Relaxed);
            return;
        }
        let pool = POOL.get_or_init(|| Pool {
            tables: (0..TABLES).map(|_| Mutex::new(Table {
                next: 0, counts: Totals::default(),
                entries: vec![Entry { key: (0, 0, 0, 0), stages: [Stage::EMPTY; 2] }; MEMBERS],
            })).collect(),
        });
        for table in &pool.tables {
            let mut table = table.lock();
            table.next = 0;
            table.counts = Totals::default();
        }
        NEXT.store(0, Relaxed);
        NO_HINT.store(0, Relaxed);
        NO_TABLE.store(0, Relaxed);
        GENERATION.fetch_add(1, Relaxed);
        WORDS_CMP_ARMED.store(true, Relaxed);
    }

    /// A member whose draw scope has no hint (a legacy walk).
    pub fn note_no_hint() { NO_HINT.fetch_add(1, Relaxed); }

    fn claim() -> Option<usize> {
        let generation = GENERATION.load(Relaxed);
        let (claimed, index) = CLAIM.get();
        if claimed == generation { return (index != usize::MAX).then_some(index); }
        let index = NEXT.fetch_add(1, Relaxed) as usize;
        if index >= TABLES {
            NO_TABLE.fetch_add(1, Relaxed);
            CLAIM.set((generation, usize::MAX));
            return None;
        }
        CLAIM.set((generation, index));
        Some(index)
    }

    /// Copy the in-scope words of one stage. A block that does not hold them all is `MISSING`.
    fn fill(into: &mut Stage, counts: &mut Totals, view: Option<&View<'_>>) {
        let Some(view) = view else {
            *into = Stage::EMPTY;
            counts.absent_stages += 1;
            return;
        };
        counts.stages += 1;
        counts.gpu_stage_words += u64::from(view.gpu_words);
        into.gpu_words = view.gpu_words;
        let res_info = USER + view.load_dwords[..view.loads.min(LOADS)].iter().map(|&w| w as usize).sum::<usize>();
        let need = view.user_count + (res_info - USER) + 2;
        if view.loads > LOADS || view.user_count > USER || need > WORDS || view.code_base < res_info || view.data.len() < view.code_base + 2 {
            into.state = MISSING;
            into.len = 0;
            counts.block_missing += 1;
            return;
        }
        let data = view.data;
        let mut len = view.user_count;
        into.words[..len].copy_from_slice(&data[..len]);
        let mut at = USER;
        for (j, &width) in view.load_dwords[..view.loads].iter().enumerate() {
            let width = width as usize;
            into.load_at[j] = (at as u16, width as u16);
            into.words[len..len + width].copy_from_slice(&data[at..at + width]);
            len += width;
            at += width;
        }
        into.words[len..len + 2].copy_from_slice(&data[view.code_base..view.code_base + 2]);
        into.state = RECORDED;
        into.user_count = view.user_count as u8;
        into.loads = view.loads as u8;
        into.code_base = view.code_base as u16;
        into.len = (len + 2) as u16;
    }

    /// Record a member's stages (vertex, pixel; None: absent) into this thread's table. No allocation: the table was made by `arm`.
    pub fn record(key: Key, stages: [Option<&View<'_>>; 2]) {
        let Some(pool) = POOL.get() else { return; };
        let Some(index) = claim() else { return; };
        let mut table = pool.tables[index].lock();
        let table = &mut *table;
        let slot = (table.next % MEMBERS as u64) as usize;
        table.next += 1;
        table.counts.members += 1;
        let entry = &mut table.entries[slot];
        entry.key = key;
        for (k, view) in stages.into_iter().enumerate() {
            fill(&mut entry.stages[k], &mut table.counts, view);
        }
    }

    /// This thread's latest record of `key`, if the ring still holds it.
    pub fn with_member<R>(key: Key, read: impl FnOnce(&Entry) -> R) -> Option<R> {
        let pool = POOL.get()?;
        let (claimed, index) = CLAIM.get();
        if claimed != GENERATION.load(Relaxed) || index == usize::MAX { return None; }
        let table = pool.tables[index].lock();
        let held = table.next.min(MEMBERS as u64);
        (1..=held).map(|back| (table.next - back) as usize % MEMBERS)
            .map(|slot| &table.entries[slot]).find(|entry| entry.key == key).map(read)
    }

    /// The window's sums over every table.
    pub fn totals() -> Totals {
        let mut sum = Totals { no_hint: NO_HINT.load(Relaxed), no_table: NO_TABLE.load(Relaxed), ..Default::default() };
        if let Some(pool) = POOL.get() {
            for table in pool.tables.iter().take(NEXT.load(Relaxed).min(TABLES as u64) as usize) {
                let c = table.lock().counts;
                sum.members += c.members;
                sum.stages += c.stages;
                sum.absent_stages += c.absent_stages;
                sum.block_missing += c.block_missing;
                sum.gpu_stage_words += c.gpu_stage_words;
            }
        }
        sum
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use super::super::ARM_TEST;

        const RESOURCES: usize = 2;

        /// A stage's SGPR block as the translation lays it out: 32 user dwords, the loads, `RESOURCES` info blocks, the code base
        /// pair, then LOD and address words. Each dword holds its own index plus `tag`, so a copy from the wrong place shows.
        fn block(widths: &[u32], tag: u32) -> (Vec<u32>, usize) {
            let res_info = USER + widths.iter().sum::<u32>() as usize;
            let code_base = res_info + 4 * RESOURCES;
            ((0..code_base + 2 + 6).map(|i| i as u32 + tag).collect(), code_base)
        }

        fn view<'a>(data: &'a [u32], code_base: usize, user_count: usize, widths: &[u32], gpu_words: bool) -> View<'a> {
            let mut load_dwords = [0u32; LOADS];
            load_dwords[..widths.len()].copy_from_slice(widths);
            View { user_count, load_dwords, loads: widths.len(), code_base, data, gpu_words }
        }

        fn expect(data: &[u32], code_base: usize, user_count: usize, widths: &[u32]) -> Vec<u32> {
            let mut words = data[..user_count].to_vec();
            words.extend_from_slice(&data[USER..USER + widths.iter().sum::<u32>() as usize]);
            words.extend_from_slice(&data[code_base..code_base + 2]);
            words
        }

        const KEY: Key = (3, 70, 2, 5);

        #[test]
        fn c2w_28_the_block_copy_holds_user_load_and_code_base_words_in_layout_order_and_nothing_else() {
            let _arm = ARM_TEST.lock();
            arm(true);
            let (vs_data, vs_cb) = block(&[4, 2], 1000);
            let (ps_data, ps_cb) = block(&[8], 5000);
            let (vs, ps) = (view(&vs_data, vs_cb, 6, &[4, 2], false), view(&ps_data, ps_cb, 3, &[8], false));
            record(KEY, [Some(&vs), Some(&ps)]);
            with_member(KEY, |entry| {
                assert_eq!(entry.key, KEY);
                let [v, p] = &entry.stages;
                assert_eq!((v.state, p.state), (RECORDED, RECORDED));
                assert_eq!(v.words(), expect(&vs_data, vs_cb, 6, &[4, 2]).as_slice());
                assert_eq!(p.words(), expect(&ps_data, ps_cb, 3, &[8]).as_slice());
                // The layout: user count, each load's offset and width, the code base offset.
                assert_eq!((v.user_count, v.loads, v.code_base), (6, 2, vs_cb as u16));
                assert_eq!(&v.load_at[..2], &[(32, 4), (36, 2)]);
                assert_eq!((p.user_count, p.loads, p.code_base, &p.load_at[..1]), (3, 1, ps_cb as u16, &[(32u16, 8u16)][..]));
                // Info, LOD and address words are not in scope: no recorded word came from there.
                let info = vs_cb - 4 * RESOURCES..vs_cb;
                assert!(v.words().iter().all(|w| !info.clone().any(|i| vs_data[i] == *w)));
            }).expect("recorded");
            let totals = totals();
            assert_eq!((totals.members, totals.stages, totals.absent_stages, totals.block_missing, totals.gpu_stage_words), (1, 2, 0, 0, 0));
            arm(false);
        }

        #[test]
        fn c2w_28_each_member_is_found_by_its_own_key_and_one_load_word_that_differs_shows_at_its_place() {
            let _arm = ARM_TEST.lock();
            arm(true);
            let widths = [4u32, 2];
            let (data, cb) = block(&widths, 1);
            let mut other = data.clone();
            // The third dword of the second load.
            other[USER + 4 + 1] ^= 0x8000_0000;
            for (key, data) in [((3, 70, 1, 5), &data), ((3, 70, 2, 5), &other)] {
                record(key, [Some(&view(data, cb, 4, &widths, false)), None]);
            }
            let first = with_member((3, 70, 1, 5), |entry| entry.stages[0].words().to_vec()).unwrap();
            let second = with_member((3, 70, 2, 5), |entry| entry.stages[0].words().to_vec()).unwrap();
            let differs: Vec<usize> = (0..first.len()).filter(|&i| first[i] != second[i]).collect();
            // user 0..4, then load 0 (4 words), then load 1: its second word sits at 4 + 4 + 1.
            assert_eq!(differs, [9]);
            assert!(with_member((3, 71, 1, 5), |_| ()).is_none());
            arm(false);
        }

        #[test]
        fn c2w_28_a_missing_pixel_stage_and_a_gpu_copied_stage_are_noted_by_stage() {
            let _arm = ARM_TEST.lock();
            arm(true);
            let (data, cb) = block(&[4], 1);
            record(KEY, [Some(&view(&data, cb, 2, &[4], true)), None]);
            with_member(KEY, |entry| {
                assert_eq!((entry.stages[0].state, entry.stages[0].gpu_words), (RECORDED, true));
                assert_eq!(entry.stages[1].state, ABSENT);
                assert_eq!(entry.stages[1].words(), &[] as &[u32]);
            }).unwrap();
            let totals = totals();
            assert_eq!((totals.stages, totals.absent_stages, totals.gpu_stage_words, totals.block_missing), (1, 1, 1, 0));
            arm(false);
        }

        #[test]
        fn c2w_28_a_block_that_does_not_fit_or_is_short_counts_block_missing_and_never_panics() {
            let _arm = ARM_TEST.lock();
            arm(true);
            // 130 load words: past the 128 kept.
            let (big, big_cb) = block(&[130], 1);
            // Data that stops before the code base pair.
            let (short, short_cb) = block(&[4], 1);
            // More loads than the layout keeps.
            let many = [1u32; LOADS + 1];
            let (lots, lots_cb) = block(&many, 1);
            let mut v = view(&lots, lots_cb, 1, &many[..LOADS], false);
            v.loads = LOADS + 1;
            record(KEY, [Some(&view(&big, big_cb, 2, &[130], false)), Some(&view(&short[..short_cb + 1], short_cb, 2, &[4], false))]);
            record((3, 70, 3, 5), [Some(&v), Some(&view(&short, short_cb, USER + 1, &[4], false))]);
            with_member(KEY, |entry| assert_eq!((entry.stages[0].state, entry.stages[1].state), (MISSING, MISSING))).unwrap();
            with_member((3, 70, 3, 5), |entry| assert_eq!((entry.stages[0].state, entry.stages[1].state), (MISSING, MISSING))).unwrap();
            assert_eq!(totals().block_missing, 4);
            arm(false);
        }

        #[test]
        fn c2w_28_the_ring_keeps_the_latest_members_without_growing_and_arming_again_clears_it() {
            let _arm = ARM_TEST.lock();
            arm(true);
            let (data, cb) = block(&[2], 1);
            let v = view(&data, cb, 1, &[2], false);
            for serial in 0..MEMBERS as u64 + 3 {
                record((0, serial, 0, 9), [Some(&v), None]);
            }
            assert!(with_member((0, 0, 0, 9), |_| ()).is_none());
            assert!(with_member((0, 2, 0, 9), |_| ()).is_none());
            assert!(with_member((0, 3, 0, 9), |_| ()).is_some());
            assert!(with_member((0, MEMBERS as u64 + 2, 0, 9), |_| ()).is_some());
            assert_eq!(totals().members, MEMBERS as u64 + 3);
            // A new window starts empty.
            arm(true);
            assert_eq!(totals(), Totals::default());
            assert!(with_member((0, MEMBERS as u64 + 2, 0, 9), |_| ()).is_none());
            arm(false);
        }

        #[test]
        fn c2w_28_each_recording_thread_claims_one_table_and_one_past_the_pool_counts_no_table() {
            let _arm = ARM_TEST.lock();
            arm(true);
            let (data, cb) = block(&[2], 1);
            for thread in 0..TABLES + 1 {
                let (data, cb) = (data.clone(), cb);
                std::thread::spawn(move || {
                    let v = view(&data, cb, 1, &[2], false);
                    record((thread, 1, 0, 9), [Some(&v), None]);
                    record((thread, 2, 0, 9), [Some(&v), None]);
                    // Its own table holds its own members.
                    assert!(with_member((thread, 2, 0, 9), |_| ()).is_some() == (thread < TABLES));
                }).join().unwrap();
            }
            let totals = totals();
            assert_eq!((totals.members, totals.no_table), (2 * TABLES as u64, 1));
            note_no_hint();
            assert_eq!(super::totals().no_hint, 1);
            arm(false);
        }

        #[test]
        fn c2w_28_off_the_flag_is_down_and_a_window_armed_without_words_cmp_records_nothing() {
            let _arm = ARM_TEST.lock();
            arm(false);
            assert!(!WORDS_CMP_ARMED.load(Relaxed));
            // A window with the hook armed, then one without: the flag drops and the next arm clears the tables.
            let (data, cb) = block(&[2], 1);
            arm(true);
            assert!(WORDS_CMP_ARMED.load(Relaxed));
            record(KEY, [Some(&view(&data, cb, 1, &[2], false)), None]);
            assert_eq!(totals().members, 1);
            arm(false);
            assert!(!WORDS_CMP_ARMED.load(Relaxed));
            arm(true);
            arm(false);
            assert_eq!(totals(), Totals::default());
        }
    }
}

const REASON_SLOTS: usize = 128;
const OWNED_SLOTS: usize = 32;
const MISS_SLOTS: usize = 64;
pub(super) const DERIVE: usize = 0;
pub(super) const STATE: usize = 1;
pub(super) const BINDS: usize = 2;
pub(super) const BINDINGS: usize = 3;
pub(super) const DRAW: usize = 4;
pub(super) const UPLOAD: usize = 5;
const PHASES: usize = 6;

pub(super) struct Price {
    on: bool,
    pub ticks: [u64; PHASES],
}

impl Price {
    pub fn new(on: bool) -> Self {
        Self { on, ticks: [0; PHASES] }
    }

    pub fn phase<T>(&mut self, n: usize, action: impl FnOnce() -> T) -> T {
        if !self.on {
            return action();
        }
        let start = crate::gpu::flightrec::now();
        let out = action();
        self.ticks[n] += crate::gpu::flightrec::now().saturating_sub(start);
        out
    }

    pub fn priced(&self) -> bool {
        self.on
    }
}

#[derive(Default, Clone, Copy)]
pub(super) struct WalkCounts {
    pub split_draws: u64,
    pub draw_calls: u64,
    pub state_calls_walk: u64,
    pub state_calls_member: u64,
    pub binds: u64,
    pub push_desc: u64,
    pub sgpr_bytes: u64,
    pub index_binds: u64,
    pub rendering_begun: u64,
    pub rendering_reused: u64,
    pub copied_records: u64,
    pub copy_bytes: u64,
    pub uploads: u64,
    pub ring_bytes_walk_max: u64,
    pub ring_bytes_flip_max: u64,
}

impl WalkCounts {
    fn add(&mut self, other: Self) {
        self.split_draws += other.split_draws;
        self.draw_calls += other.draw_calls;
        self.state_calls_walk += other.state_calls_walk;
        self.state_calls_member += other.state_calls_member;
        self.binds += other.binds;
        self.push_desc += other.push_desc;
        self.sgpr_bytes += other.sgpr_bytes;
        self.index_binds += other.index_binds;
        self.rendering_begun += other.rendering_begun;
        self.rendering_reused += other.rendering_reused;
        self.copied_records += other.copied_records;
        self.copy_bytes += other.copy_bytes;
        self.uploads += other.uploads;
        self.ring_bytes_walk_max = self.ring_bytes_walk_max.max(other.ring_bytes_walk_max);
        self.ring_bytes_flip_max = self.ring_bytes_flip_max.max(other.ring_bytes_flip_max);
    }
}

#[derive(Clone, Copy)]
struct Owned {
    family: (u32, i32),
    walks: u64,
    members: u64,
}

pub struct ThreadCounts {
    pub walks_seen: u64,
    pub walks_owned: u64,
    pub walks_returned: u64,
    unheld: u64,
    foreign_shader: u64,
    store_miss: u64,
    ring_full: u64,
    counts: WalkCounts,
    reasons: [Option<(&'static str, u64)>; REASON_SLOTS],
    owned: [Option<Owned>; OWNED_SLOTS],
    misses: [Option<ProgramShape>; MISS_SLOTS],
    dropped: u64,
    priced_draws: u64,
    ticks: [u64; PHASES],
}

impl Default for ThreadCounts {
    fn default() -> Self {
        Self {
            walks_seen: 0,
            walks_owned: 0,
            walks_returned: 0,
            unheld: 0,
            foreign_shader: 0,
            store_miss: 0,
            ring_full: 0,
            counts: WalkCounts::default(),
            reasons: [None; REASON_SLOTS],
            owned: [None; OWNED_SLOTS],
            misses: [None; MISS_SLOTS],
            dropped: 0,
            priced_draws: 0,
            ticks: [0; PHASES],
        }
    }
}

impl ThreadCounts {
    /// One recorder-local flush after ownership or refusal, never per draw.
    pub(super) fn owned(&mut self, family: Family, counts: WalkCounts, price: Price) {
        self.walks_seen += 1;
        self.walks_owned += 1;
        self.counts.add(counts);
        self.add_owned(Owned {
            family: (family.rva, family.draw_index),
            walks: 1,
            members: counts.split_draws,
        });
        if price.priced() {
            self.priced_draws += counts.split_draws;
            for (sum, ticks) in self.ticks.iter_mut().zip(price.ticks) {
                *sum += ticks;
            }
        }
    }

    pub(super) fn returned(&mut self, reason: NotOwned, key: Option<ProgramShape>) {
        self.walks_seen += 1;
        self.walks_returned += 1;
        self.unheld += u64::from(reason.field == "unheld");
        self.foreign_shader += u64::from(reason.field == "foreign_shader");
        self.store_miss += u64::from(reason.field == "store_miss");
        self.ring_full += u64::from(reason.field == "ring_full");
        self.add_reason(reason.field, 1);
        if let Some(key) = key {
            self.add_miss(key);
        }
    }

    fn add_reason(&mut self, field: &'static str, count: u64) {
        let slot = self.reasons.iter_mut().find(|s| s.is_none_or(|(f, _)| f == field));
        if let Some(slot) = slot {
            *slot = Some((field, count + slot.map_or(0, |(_, n)| n)));
        } else {
            self.dropped += count;
        }
    }

    fn add_owned(&mut self, own: Owned) {
        let slot = self.owned.iter_mut().find(|s| s.is_none_or(|p| p.family == own.family));
        if let Some(slot) = slot {
            let p = slot.get_or_insert(Owned {
                family: own.family,
                walks: 0,
                members: 0,
            });
            p.walks += own.walks;
            p.members += own.members;
        } else {
            self.dropped += own.walks;
        }
    }

    fn add_miss(&mut self, key: ProgramShape) {
        let slot = self.misses.iter_mut().find(|slot| slot.is_none_or(|k| k == key));
        if let Some(slot) = slot {
            *slot = Some(key);
        } else {
            self.dropped += 1;
        }
    }

    pub fn missing_program_shapes(&self) -> impl Iterator<Item = ProgramShape> + '_ {
        self.misses.iter().flatten().copied()
    }

    /// Merge after draining recorder-local counters outside measured work.
    pub fn merge(&mut self, other: &Self) {
        self.walks_seen += other.walks_seen;
        self.walks_owned += other.walks_owned;
        self.walks_returned += other.walks_returned;
        self.unheld += other.unheld;
        self.foreign_shader += other.foreign_shader;
        self.store_miss += other.store_miss;
        self.ring_full += other.ring_full;
        self.counts.add(other.counts);
        self.dropped += other.dropped;
        self.priced_draws += other.priced_draws;
        for (total, &ticks) in self.ticks.iter_mut().zip(&other.ticks) {
            *total += ticks;
        }
        for &(field, n) in other.reasons.iter().flatten() {
            self.add_reason(field, n);
        }
        for &own in other.owned.iter().flatten() {
            self.add_owned(own);
        }
        for key in other.missing_program_shapes() {
            self.add_miss(key);
        }
    }

    pub fn line(&self, label: &str, epoch: u64, arm: u8) -> String {
        let mut reasons = String::new();
        for (field, n) in self.reasons.iter().flatten() {
            if !reasons.is_empty() {
                reasons.push(',');
            }
            let _ = write!(reasons, "{field}:{n}");
        }
        if reasons.is_empty() {
            reasons.push('-');
        }
        let store_lookups = if super::store::startup::enabled() && crate::gpu::tune::native_pass() != 0 {
            format!(" store_lookups={}", STORE_LOOKUPS.load(Relaxed))
        } else {
            String::new()
        };
        let c = self.counts;
        let copy = copy_name(arm);
        let mut host_constants = String::new();
        for row in DEFAULTS
            .iter()
            .filter(|row| matches!(row.source, DefaultSource::HostConstant { .. }))
        {
            if !host_constants.is_empty() {
                host_constants.push(',');
            }
            host_constants.push_str(row.field);
        }
        if host_constants.is_empty() {
            host_constants.push('-');
        }
        format!(
            "NPASS C2 label={label} epoch={epoch} arm={arm} copy={copy} walks_seen={} walks_owned={} walks_returned={} reasons={reasons} split_draws={} state_calls_walk={} state_calls_member={} binds={} push_desc={} sgpr_bytes={} index_binds={} uploads={} upload_bytes={} ring_bytes_walk_max={} ring_bytes_flip_max={} ring_full={} rendering_begun={} rendering_reused={} unheld={} foreign_shader={} store_miss={}{store_lookups} host_constants={host_constants} copied_records={} draw_calls={} dropped={}",
            self.walks_seen,
            self.walks_owned,
            self.walks_returned,
            c.split_draws,
            c.state_calls_walk,
            c.state_calls_member,
            c.binds,
            c.push_desc,
            c.sgpr_bytes,
            c.index_binds,
            c.uploads,
            c.copy_bytes,
            c.ring_bytes_walk_max,
            c.ring_bytes_flip_max,
            self.ring_full,
            c.rendering_begun,
            c.rendering_reused,
            self.unheld,
            self.foreign_shader,
            self.store_miss,
            c.copied_records,
            c.draw_calls,
            self.dropped,
        )
    }

    pub fn owned_lines<'a>(&'a self, label: &'a str) -> impl Iterator<Item = String> + 'a {
        self.owned.iter().flatten().map(move |own| {
            format!(
                "NPASS C2_OWNED label={label} walk=+{:#x} draw_index={} walks={} members={}",
                own.family.0, own.family.1, own.walks, own.members
            )
        })
    }
}

fn copy_name(arm: u8) -> &'static str {
    if matches!(arm, 1 | 3) { "ring" } else { "none" }
}

#[derive(Default)]
struct PriceThreads {
    largest_ticks: f64,
    count: u64,
}

impl PriceThreads {
    fn note(&mut self, ticks: f64) {
        self.largest_ticks = self.largest_ticks.max(ticks);
        self.count += 1;
    }
}

pub fn price_line(label: &str, arm: u8, recorders: &[ThreadCounts], flips: u64, hz: u64) -> String {
    let mut ticks = [0; PHASES];
    let mut draws = 0;
    let mut thread_price = PriceThreads::default();
    for c in recorders.iter().filter(|c| c.priced_draws > 0) {
        for (sum, &t) in ticks.iter_mut().zip(&c.ticks) {
            *sum += t;
        }
        draws += c.priced_draws;
        thread_price.note(c.ticks.iter().sum::<u64>() as f64);
    }
    let total = ticks.iter().sum::<u64>();
    let price = |ticks, scale, denominator| {
        if draws == 0 || denominator == 0 || hz == 0 {
            "unavailable".into()
        } else {
            format!("{:.3}", ticks as f64 * scale / hz as f64 / denominator as f64)
        }
    };
    let [derive, state, binds, bindings, draw, upload] = ticks.map(|t| price(t, 1e9, draws));
    let ns = price(total, 1e9, draws);
    let us = price(total, 1e6, flips);
    let thread_us = if draws == 0 || flips == 0 || hz == 0 { "unavailable".to_owned() }
        else { format!("{:.3}", thread_price.largest_ticks * 1e6 / hz as f64 / flips as f64) };
    let threads = thread_price.count;
    let copy = copy_name(arm);
    format!(
        "NPASS C2_PRICE label={label} arm={arm} copy={copy} draws={draws} derive_ns={derive} upload_ns={upload} state_ns={state} binds_ns={binds} bindings_ns={bindings} draw_ns={draw} ns_per_draw={ns} us_per_flip={us} largest_thread_us={thread_us} threads={threads}"
    )
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) enum C2Phase {
    Preflight, Sync, Bindings, Resolve, State, Issue, Close,
}

pub(in crate::gpu::native_pass) const C2_PHASES: [&str; 7] = ["preflight", "sync", "bindings", "resolve", "state", "issue", "close"];
const C2_THREADS: usize = 64;

#[derive(Clone, Copy, Default)]
pub(in crate::gpu::native_pass) struct C2Work {
    pub prepared: u64,
    pub owned: u64,
    pub given_up: u64,
    pub emitted: u64,
    pub other: u64,
    pub sync_waited: u64,
    pub sync_wait_ticks: u64,
}

impl C2Work {
    fn fields(self) -> [u64; 7] {
        [self.prepared, self.owned, self.given_up, self.emitted, self.other, self.sync_waited, self.sync_wait_ticks]
    }

    fn read([prepared, owned, given_up, emitted, other, sync_waited, sync_wait_ticks]: [u64; 7]) -> Self {
        Self { prepared, owned, given_up, emitted, other, sync_waited, sync_wait_ticks }
    }
}

pub(in crate::gpu::native_pass) struct C2Price {
    clock: Option<fn() -> u64>,
    ticks: [u64; C2_PHASES.len()],
    hits: [u64; C2_PHASES.len()],
    total_ticks: u64,
    work: C2Work,
}

/// Exclusive C2 phase measurements for a submitted whole-pass part.
#[derive(Clone, Copy, Default)]
pub(in crate::gpu) struct WholePassPrice {
    pub(in crate::gpu::native_pass) ticks: [u64; C2_PHASES.len()],
    pub(in crate::gpu::native_pass) pairs: [u64; C2_PHASES.len()],
    pub(in crate::gpu::native_pass) wait_ticks: u64,
    pub(in crate::gpu::native_pass) waited_parts: u64,
    pub(in crate::gpu::native_pass) wait_pairs: u64,
    pub(in crate::gpu::native_pass) thread: u32,
    pub(in crate::gpu::native_pass) not_applicable: u8,
}

pub(in crate::gpu) struct PartPriceStart {
    ticks: [u64; C2_PHASES.len()],
    pairs: [u64; C2_PHASES.len()],
    work: C2Work,
    thread: u32,
}

impl WholePassPrice {
    pub(in crate::gpu::native_pass) fn complete(self) -> bool {
        use C2Phase::{Issue, Sync};
        self.thread != 0
            && self.pairs[Issue as usize] != 0
            && self.pairs.iter().zip(self.ticks).enumerate().all(|(i, (&pairs, ticks))| {
                (pairs != 0 && self.not_applicable & (1 << i) == 0)
                    || (pairs == 0 && ticks == 0 && self.not_applicable & (1 << i) != 0)
            })
            && self.wait_pairs <= self.pairs[Sync as usize]
            && self.wait_ticks <= self.ticks[Sync as usize]
            && self.waited_parts == u64::from(self.wait_pairs > 0)
            && (self.wait_pairs != 0 || self.wait_ticks == 0)
    }
}

impl C2Price {
    pub(in crate::gpu::native_pass) fn new(armed: bool) -> Self {
        Self::with_clock(armed, crate::gpu::flightrec::now)
    }

    pub(in crate::gpu::native_pass) fn with_clock(armed: bool, clock: fn() -> u64) -> Self {
        Self { clock: armed.then_some(clock), ticks: [0; C2_PHASES.len()],
            hits: [0; C2_PHASES.len()], total_ticks: 0, work: C2Work::default() }
    }

    pub(in crate::gpu::native_pass) fn note(&mut self, phase: C2Phase, ticks: u64) {
        if self.clock.is_none() { return; }
        self.hits[phase as usize] += 1;
        self.ticks[phase as usize] += ticks;
        self.total_ticks += ticks;
    }

    pub(in crate::gpu::native_pass) fn phase<T>(&mut self, phase: C2Phase, action: impl FnOnce(&mut Self) -> T) -> T {
        let Some(clock) = self.clock else { return action(self); };
        let nested = self.total_ticks;
        let start = clock();
        let result = action(self);
        let elapsed = clock().saturating_sub(start);
        self.note(phase, elapsed.saturating_sub(self.total_ticks - nested));
        result
    }

    /// The waiter supplies whether its existing read sync actually waited.
    pub(in crate::gpu::native_pass) fn sync<T>(&mut self, action: impl FnOnce() -> (T, bool)) -> T {
        if self.clock.is_none() { return action().0; }
        let before = self.ticks[C2Phase::Sync as usize];
        let (result, waited) = self.phase(C2Phase::Sync, |_| action());
        if waited {
            self.work.sync_waited += 1;
            self.work.sync_wait_ticks += self.ticks[C2Phase::Sync as usize] - before;
        }
        result
    }

    /// Start at the part's first charged operation, after rejected attempts.
    pub(in crate::gpu::native_pass) fn whole_pass_begin(&self) -> Option<PartPriceStart> {
        self.clock?;
        Some(PartPriceStart {
            ticks: self.ticks, pairs: self.hits, work: self.work,
            thread: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
        })
    }

    /// Consume the start on the issuing worker before handing off to settlement.
    /// Mark omitted phases only after checking that the part never needed them.
    pub(in crate::gpu::native_pass) fn whole_pass(
        &self, start: PartPriceStart, omitted: &[C2Phase],
    ) -> Option<WholePassPrice> {
        self.clock?;
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        if thread != start.thread || self.work.given_up != start.work.given_up { return None; }
        let mut ticks = [0; C2_PHASES.len()];
        let mut pairs = [0; C2_PHASES.len()];
        for i in 0..C2_PHASES.len() {
            ticks[i] = self.ticks[i].checked_sub(start.ticks[i])?;
            pairs[i] = self.hits[i].checked_sub(start.pairs[i])?;
        }
        let wait_pairs = self.work.sync_waited.checked_sub(start.work.sync_waited)?;
        Some(WholePassPrice {
            ticks, pairs, wait_pairs, thread,
            wait_ticks: self.work.sync_wait_ticks.checked_sub(start.work.sync_wait_ticks)?,
            waited_parts: u64::from(wait_pairs != 0),
            not_applicable: omitted.iter().fold(0, |mask, phase| mask | 1 << (*phase as usize)),
        })
    }

    pub(super) fn prepared(&mut self) {
        if self.clock.is_some() { self.work.prepared += 1; }
    }

    pub(super) fn emitted(&mut self, first: bool, family: Family) {
        if self.clock.is_none() { return; }
        self.work.owned += u64::from(first);
        self.work.emitted += 1;
        self.work.other += u64::from(!family.fits() || family.draw_index != 0);
    }

    pub(in crate::gpu::native_pass) fn given_up(&mut self) {
        if self.clock.is_some() { self.work.given_up += 1; }
    }
}

struct C2Thread {
    id: AtomicU32,
    ticks: [AtomicU64; C2_PHASES.len()],
    hits: [AtomicU64; C2_PHASES.len()],
    work: [AtomicU64; 7],
}

impl C2Thread {
    const fn new() -> Self {
        Self { id: AtomicU32::new(0), ticks: [const { AtomicU64::new(0) }; C2_PHASES.len()],
            hits: [const { AtomicU64::new(0) }; C2_PHASES.len()], work: [const { AtomicU64::new(0) }; 7] }
    }

    fn fold(&self, price: &C2Price) {
        for (cell, value) in self.ticks.iter().chain(&self.hits).chain(&self.work)
            .zip(price.ticks.into_iter().chain(price.hits).chain(price.work.fields()))
        {
            if value != 0 { cell.fetch_add(value, Relaxed); }
        }
    }
}

pub(in crate::gpu::native_pass) struct C2Prices {
    threads: [C2Thread; C2_THREADS],
    overflow: C2Thread,
}

impl C2Prices {
    pub(in crate::gpu::native_pass) const fn new() -> Self {
        Self { threads: [const { C2Thread::new() }; C2_THREADS], overflow: C2Thread::new() }
    }

    pub(in crate::gpu::native_pass) fn fold(&self, price: &C2Price) {
        if price.hits.iter().all(|&hits| hits == 0) && price.work.fields().iter().all(|&v| v == 0) { return; }
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        // The window owns these slots. Recorders never wait at flush.
        let thread = self.threads.iter().find(|thread| {
            let id = thread.id.load(Relaxed);
            id == tid || id == 0 && match thread.id.compare_exchange(0, tid, Relaxed, Relaxed) {
                Ok(_) => true,
                Err(id) => id == tid,
            }
        }).unwrap_or(&self.overflow);
        thread.fold(price);
    }
}

#[derive(Default)]
pub(in crate::gpu::native_pass) struct C2Summary {
    pub work: C2Work,
    hits: [u64; C2_PHASES.len()],
    net: [f64; C2_PHASES.len()],
    overhead: f64,
    threads: PriceThreads,
    overflow: bool,
}

impl C2Summary {
    pub(in crate::gpu::native_pass) fn collect(prices: Option<&C2Prices>, pair: f64) -> Self {
        let Some(prices) = prices else { return Self::default(); };
        let mut summary = Self::default();
        let mut work = [0; 7];
        for thread in prices.threads.iter().chain(std::iter::once(&prices.overflow)) {
            let mut thread_ticks = 0.0;
            for i in 0..C2_PHASES.len() {
                let hits = thread.hits[i].load(Relaxed);
                let ticks = thread.ticks[i].load(Relaxed) as f64;
                let overhead = (pair * hits as f64).min(ticks);
                let net = ticks - overhead;
                summary.hits[i] += hits;
                summary.overhead += overhead;
                summary.net[i] += net;
                thread_ticks += net;
            }
            for (total, field) in work.iter_mut().zip(&thread.work) { *total += field.load(Relaxed); }
            // Each slot accumulates every recording on the same thread.
            if thread.id.load(Relaxed) != 0 {
                summary.threads.note(thread_ticks);
            } else if thread.hits.iter().chain(&thread.work).any(|cell| cell.load(Relaxed) != 0) {
                summary.overflow = true;
            }
        }
        summary.work = C2Work::read(work);
        summary
    }

    pub(in crate::gpu::native_pass) fn render_price(&self, out: &mut String, label: &str, flips: u64, hz: u64, pair: f64) {
        let hits = self.hits.iter().sum::<u64>();
        let scale = |ticks, unit| if hz == 0 { 0.0 } else { ticks * unit / hz as f64 };
        let per_flip_us = |ticks| if flips == 0 { 0.0 } else { scale(ticks, 1e6) / flips as f64 };
        let rate = per_flip_us(self.net.iter().sum::<f64>());
        let largest = if self.overflow { "unavailable".to_owned() } else { format!("{:.3}", per_flip_us(self.threads.largest_ticks)) };
        let pair = if hits == 0 { 0.0 } else { pair };
        let overhead = scale(self.overhead, 1e9);
        let wait = self.sync_wait_us(hz, pair);
        let (draws, waited, threads) = (self.work.emitted, self.work.sync_waited, self.threads.count);
        let _ = write!(out, "NPASS C2_PRICE label={label} draws={draws} hits={hits} us_per_flip={rate:.3} largest_thread_us={largest} threads={threads} timer_pair_ticks={pair:.3} timer_overhead_ns={overhead:.3} sync_waited_parts={waited} sync_wait_us={wait:.3}");
        for (i, name) in C2_PHASES.iter().enumerate() {
            let ns = scale(self.net[i], 1e9);
            let hits = self.hits[i];
            let _ = write!(out, " {name}_ns={ns:.3} {name}_hits={hits}");
        }
        out.push('\n');
    }

    /// Read-only, for the NATIVE_COST row: the window's net ticks per phase (timer pairs removed, `C2_PHASES`
    /// order), the timer overhead in ticks, and the busiest thread's net ticks (None when thread slots overflowed).
    /// These are the sums `render_price` prints; nothing is measured here.
    pub(in crate::gpu::native_pass) fn cost_ticks(&self) -> ([f64; C2_PHASES.len()], f64, Option<f64>) {
        (self.net, self.overhead, (!self.overflow).then_some(self.threads.largest_ticks))
    }

    pub(in crate::gpu::native_pass) fn sync_wait_us(&self, hz: u64, pair: f64) -> f64 {
        if hz == 0 { return 0.0; }
        (self.work.sync_wait_ticks as f64 - pair * self.work.sync_waited as f64).max(0.0) * 1e6 / hz as f64
    }
}

pub fn default_line(row: DefaultRow) -> String {
    let name = row.field;
    match row.source {
        DefaultSource::GameWord { field, source } => {
            format!("NPASS C2_DEFAULT field={name} class=1 reader={field} source={source:?}")
        }
        DefaultSource::ConsoleReset { value, source } => {
            format!("NPASS C2_DEFAULT field={name} class=console_reset value={value:#x} source={source:?}")
        }
        DefaultSource::HostConstant { value, why } => {
            format!("NPASS C2_DEFAULT field={name} class=host_constant value={value:#x} source={why:?}")
        }
        DefaultSource::Unreadable(source) => {
            format!("NPASS C2_DEFAULT field={name} class=unreadable source={source:?}")
        }
    }
}
