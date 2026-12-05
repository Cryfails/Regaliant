//! UE checks that read the shared depth-pass record.
//!
//! A record is only built while the packet capture is armed at startup. Each test
//! therefore runs again in a child process that starts with that request, and the
//! body runs there. Records are built through the builder, one feed call at a time.

use super::record::key_of;
use super::*;
use crate::gpu::native_pass::direct::span::consumed::{Storage, Words};
use crate::gpu::native_pass::packet::depth_pass as dp;
use crate::gpu::native_pass::packet::spot::{
    self, ClearCapture, ClearOutcome, Identity, PairSlice, SpotPassCapture, ViewportBranch, ViewportWrite,
};
use crate::hle::libs::agc::pm4_hdr;

const EPOCH_A: u64 = 731;
const CLOSED: u32 = 0x0400_0000;
const OPEN2: u32 = 0x0800_0000;
const VIEWPORT: u32 = 0x10f;
const CLIP: u32 = 0x204;
const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];

/// Runs the body in a child process that was started with the capture armed.
fn child(path: &str) -> bool {
    const CHILD: &str = "NPASS_UE_RECORD_CHILD";
    if std::env::var_os(CHILD).is_some() {
        return true;
    }
    let test = path.split_once("::").unwrap().1;
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .env("DS_NATIVE_PASS_HOOKS", "1")
        .env("DS_NATIVE_PASS", "0")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

macro_rules! isolated {
    ($name:ident, $body:expr) => {
        #[test]
        fn $name() {
            if child(concat!(module_path!(), "::", stringify!($name))) {
                ($body)();
            }
        }
    };
}

fn armed(test: impl FnOnce(&Arc<Armed>)) {
    arm(EPOCH_A, true);
    let armed = Armed::new(EPOCH_A).unwrap();
    test(&armed);
    stop();
}

fn counter(armed: &Armed, name: &str) -> u64 {
    let mut row = String::new();
    append_row(&mut row, armed, EPOCH_A, 1);
    row.split_ascii_whitespace()
        .find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
        .unwrap()
}

#[derive(Clone, Copy)]
struct Who {
    cb: dp::Construction,
    root: u64,
    table: u64,
    encoder: u64,
    entry: u32,
}

const FIRST: Who = Who {
    cb: dp::Construction { object: 0x40, id: 1, stamp_generation: 2, route_generation: 3, producer: 7 },
    root: 0x1000,
    table: 0x3000,
    encoder: 0x5000,
    entry: 0,
};

const SECOND: Who = Who {
    cb: dp::Construction { object: 0x80, id: 5, stamp_generation: 12, route_generation: 13, producer: 9 },
    root: 0x8000,
    table: 0x9000,
    encoder: 0xa000,
    entry: 1,
};

impl Who {
    fn accepted(self) -> dp::Accepted {
        dp::Accepted { epoch: EPOCH_A, queue: crate::gpu::GFX, submission: 6, entry: self.entry }
    }

    fn storage(self, part: u64) -> Storage {
        Storage {
            allocation: 1 + 8 * u64::from(self.entry) + part,
            generation: 9,
            mapping: MAP_GEN.load(Acquire),
            version: 7,
        }
    }

    fn header(self, count: u32) -> [u32; 4] {
        [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), self.table as u32, (self.table >> 32) as u32, count]
    }

    fn call(self, target: u64, dwords: u32) -> [u32; 4] {
        [pm4_hdr(op::INDIRECT_BUFFER, 3, false), target as u32, (target >> 32) as u32, dwords]
    }

    fn child_cb(self) -> dp::Construction {
        dp::Construction { object: self.cb.object + 0x20, id: self.cb.id + 1, ..self.cb }
    }

    fn child_at(self) -> u64 {
        self.root + 0x1000
    }
}

fn set_clip(word: u32) -> [u32; 3] {
    [pm4_hdr(op::SET_CONTEXT_REG, 2, false), CLIP, word]
}

fn viewport_pairs() -> [[u32; 2]; 6] {
    std::array::from_fn(|i| [VIEWPORT + i as u32, i as u32 + 20])
}

fn capture(who: Who) -> Arc<SpotPassCapture> {
    let id = Identity {
        epoch: EPOCH_A,
        producer: who.cb.producer,
        encoder: who.encoder,
        cb: who.cb.object,
        mapping: who.storage(0).mapping,
        generation: Some(spot::Generation::Ordered(who.cb.route_generation)),
        bind_serial: 10,
    };
    let pairs = viewport_pairs();
    let slice = Arc::new(PairSlice {
        caller: 0x911f3c,
        source: 0x7000,
        block: who.root,
        data_cb: 0x6000,
        data_bounds: [who.table, who.table + 48, who.table],
        arena: who.table,
        table_at_append: who.table,
        header_at_append: who.header(6),
        capacity: 6,
        remaining: 0,
        front_cursor: who.root + 16,
        first_pair: 0,
        position: who.table,
        pairs: Box::new(pairs),
    });
    let viewport = Arc::new(ViewportWrite { identity: id, words: pairs.map(|p| p[1]), slice });
    Arc::new(SpotPassCapture {
        identity: id,
        set: Some([0; 80]),
        bind: Default::default(),
        stencil_address: None,
        targets: None,
        depth: None,
        colours: Default::default(),
        viewport: Some(ViewportBranch::Emitted(Some(viewport))),
        clear: ClearCapture { outcome: Some(ClearOutcome::NoOp), ..Default::default() },
        calls: Vec::new(),
        optional_drawer_taken: Some(false),
        raster: None,
        fade_return: Some(0xa130c1),
        refusals: Vec::new(),
        view: 0,
    })
}

fn lifetime(who: Who, construction: dp::Construction, range: Range<u64>, storage: usize) -> dp::Lifetime {
    dp::Lifetime {
        construction,
        cursor: range.end,
        accepted: range.clone(),
        bounds: range,
        first_use: who.accepted(),
        lifecycle: Box::new([dp::Lifecycle::Construct]),
        producer_history: Ok(()),
        storage,
    }
}

struct Spec {
    words: Vec<u32>,
    pairs: Vec<[u32; 2]>,
    setup_cursor: u64,
    /// Words the accepted entry holds past the executed window.
    slack: u64,
    child: Option<Vec<u32>>,
    prior: Result<Vec<dp::Write>, dp::Refusal>,
}

impl Spec {
    fn new(words: Vec<u32>, pairs: &[[u32; 2]], setup_cursor: u64) -> Self {
        Self { words, pairs: pairs.to_vec(), setup_cursor, slack: 0, child: None, prior: Ok(Vec::new()) }
    }
}

fn builder(who: Who, plan: Spec) -> dp::Builder {
    let window = who.root..who.root + 4 * plan.words.len() as u64;
    let accepted = who.root..window.end + 4 * plan.slack;
    let mut protected = vec![Words::immutable(who.storage(0), who.root, plan.words.into()).unwrap()];
    let mut lifetimes = vec![lifetime(who, who.cb, accepted, 0)];
    lifetimes[0].cursor = lifetimes[0].bounds.end;
    if !plan.pairs.is_empty() {
        protected.push(Words::immutable(who.storage(1), who.table, plan.pairs.as_flattened().into()).unwrap());
    }
    if let Some(words) = plan.child {
        let range = who.child_at()..who.child_at() + 4 * words.len() as u64;
        lifetimes.push(lifetime(who, who.child_cb(), range, protected.len()));
        protected.push(Words::immutable(who.storage(2), who.child_at(), words.into()).unwrap());
    }
    let input = dp::Input {
        accepted: who.accepted(),
        lifetimes,
        protected,
        prior_writes: plan.prior,
        handover: None,
        root_window: window,
        root_draw_ordinal: 0,
        setup_cursor: plan.setup_cursor,
    };
    dp::arm(true, || Ok(capture(who)), || Ok(input)).unwrap().expect("the capture is armed")
}

fn put_in(b: &mut dp::Builder, cb: dp::Construction, address: u64, words: &[u32]) -> dp::Occurrence {
    b.fetch(
        address,
        words,
        Some(dp::Emit { producer: cb.producer, invocation: address, site: 0x100, construction: cb, destination: address, words }),
    )
    .unwrap()
}

fn put(b: &mut dp::Builder, who: Who, address: u64, words: &[u32]) -> dp::Occurrence {
    put_in(b, who.cb, address, words)
}

fn key(who: Who, at: dp::Occurrence, ordinal: u32) -> reach::DrawKey {
    reach::DrawKey {
        packet: at.packet,
        sequence: who.accepted().submission,
        entry: who.entry,
        ordinal,
        depth: at.depth,
        callers: at.callers,
    }
}

fn load_pairs(b: &mut dp::Builder, who: Who, pairs: &[[u32; 2]], scope: dp::PairScope, early: bool) {
    let count = pairs.len() as u32;
    let at = put(b, who, who.root, &who.header(count));
    b.pair_window(
        at,
        dp::PairWindow {
            data_bounds: who.table..who.table + u64::from(count) * 8,
            opened_before_setup: early,
            scope,
            storage: 1,
            committed_count: count,
        },
    )
    .unwrap();
    for (i, &pair) in pairs.iter().enumerate() {
        let index = i as u32;
        let receipt = (pair[0] == CLIP).then_some(dp::SetterReceipt {
            at,
            producer: who.cb.producer,
            construction: who.cb,
            encoder: who.encoder,
            encoder_cb: who.cb.object,
            invocation: 8,
            site: 19,
            table: who.storage(1),
            index,
            pair_address: who.table + 8 * u64::from(index),
            committed_pair: pair,
            count_address: who.root + 12,
            committed_count: index + 1,
            cached_address: who.encoder + 0xfc,
            cached_word: pair[1],
        });
        b.pair(at, index, pair, receipt).unwrap();
    }
}

/// The clip word comes from a direct SET. One draw.
fn set_pass(who: Who) -> dp::Record {
    let pairs = viewport_pairs();
    let words = [&who.header(6)[..], &set_clip(CLOSED), &DRAW].concat();
    let mut b = builder(who, Spec::new(words, &pairs, who.root));
    load_pairs(&mut b, who, &pairs, dp::PairScope::Pass, false);
    b.bind_viewport().unwrap();
    put(&mut b, who, who.root + 16, &set_clip(CLOSED));
    let draw = put(&mut b, who, who.root + 28, &DRAW);
    b.use_draw(draw, key(who, draw, 0), 1, Ok(Vec::new())).unwrap();
    b.finish().unwrap()
}

/// The clip word is the last pair of a block opened before setup. Draw at root + 16.
struct Open {
    b: dp::Builder,
    who: Who,
}

fn open_pair_pass(who: Who, word: u32, slack: u64, prior: Result<Vec<dp::Write>, dp::Refusal>) -> Open {
    let pairs = [viewport_pairs().as_slice(), &[[CLIP, word]]].concat();
    let words = [&who.header(7)[..], &DRAW].concat();
    let mut plan = Spec::new(words, &pairs, who.root + 16);
    plan.slack = slack;
    plan.prior = prior;
    let mut b = builder(who, plan);
    load_pairs(&mut b, who, &pairs, dp::PairScope::Pass, true);
    b.bind_viewport().unwrap();
    Open { b, who }
}

impl Open {
    fn finish(mut self) -> dp::Record {
        let draw = put(&mut self.b, self.who, self.who.root + 16, &DRAW);
        self.b.use_draw(draw, key(self.who, draw, 0), 1, Ok(Vec::new())).unwrap();
        self.b.finish().unwrap()
    }
}

fn pair_pass(who: Who, word: u32) -> dp::Record {
    open_pair_pass(who, word, 0, Ok(Vec::new())).finish()
}

/// Two draws. The first one writes into the stream the pass consumed.
fn write_pass(who: Who, prior: Result<Vec<dp::Write>, dp::Refusal>) -> dp::Record {
    let pairs = viewport_pairs();
    let words = [&who.header(6)[..], &set_clip(CLOSED), &DRAW, &DRAW].concat();
    let mut plan = Spec::new(words, &pairs, who.root);
    plan.prior = prior;
    let mut b = builder(who, plan);
    load_pairs(&mut b, who, &pairs, dp::PairScope::Pass, false);
    b.bind_viewport().unwrap();
    put(&mut b, who, who.root + 16, &set_clip(CLOSED));
    let first = put(&mut b, who, who.root + 28, &DRAW);
    let overwrite = dp::Write {
        at: Some(first),
        queue: crate::gpu::GFX,
        submission: who.accepted().submission,
        range: who.root..who.root + 4,
        complete_through: 0,
    };
    b.use_draw(first, key(who, first, 0), 1, Ok(vec![overwrite])).unwrap();
    let second = put(&mut b, who, who.root + 40, &DRAW);
    b.use_draw(second, key(who, second, 1), 1, Ok(Vec::new())).unwrap();
    b.finish().unwrap()
}

/// An indirect buffer holding one draw, then a draw in the root.
fn child_pass(who: Who) -> dp::Record {
    let pairs = viewport_pairs();
    let call = who.call(who.child_at(), 3);
    let words = [&who.header(6)[..], &set_clip(CLOSED), &call, &DRAW].concat();
    let mut plan = Spec::new(words, &pairs, who.root);
    plan.child = Some(DRAW.to_vec());
    let mut b = builder(who, plan);
    load_pairs(&mut b, who, &pairs, dp::PairScope::Pass, false);
    b.bind_viewport().unwrap();
    put(&mut b, who, who.root + 16, &set_clip(CLOSED));
    let at = put(&mut b, who, who.root + 28, &call);
    b.child(at, 1).unwrap();
    let inner = put_in(&mut b, who.child_cb(), who.child_at(), &DRAW);
    b.use_draw(inner, key(who, inner, 0), 1, Ok(Vec::new())).unwrap();
    b.child_end().unwrap();
    let draw = put(&mut b, who, who.root + 44, &DRAW);
    b.use_draw(draw, key(who, draw, 0), 1, Ok(Vec::new())).unwrap();
    b.finish().unwrap()
}

fn occ_of(record: &dp::Record) -> Occurrence {
    let accepted = record.accepted();
    let root = &record.lifetimes()[0];
    Occurrence {
        epoch: accepted.epoch,
        queue: accepted.queue,
        original: accepted.entry,
        ordinal: accepted.entry,
        base: root.accepted.start,
        words: ((root.accepted.end - root.accepted.start) / 4) as u32,
    }
}

fn root_key(record: &dp::Record) -> Lifetime {
    key_of(&record.lifetimes()[0])
}

fn root_call(record: &dp::Record) -> Call {
    let occurrence = occ_of(record);
    Call {
        occurrence,
        parent: Some(root_key(record)),
        path: [0; MAX_DEPTH as usize],
        depth: 0,
        base: occurrence.base,
        words: occurrence.words,
    }
}

fn site(address: u64) -> Site {
    Site { address, depth: 0, path: [0; MAX_DEPTH as usize] }
}

/// The submit owner's proofs: the seal of each accepted occurrence. The rest is the record's.
struct Outer(Vec<Sealed>);

impl Proofs for Outer {
    fn seal(&self, occurrence: Occurrence, sequence: u64) -> Verdict<Sealed> {
        self.0
            .iter()
            .copied()
            .find(|seal| seal.position.submission == sequence && seal.position.ordinal == occurrence.ordinal)
            .ok_or(Refusal::from(Cause::Identity))
    }

    fn receipts_complete(&self, _: Call) -> Verdict<()> {
        Ok(())
    }
}

fn seal_of(record: &dp::Record, predecessor: Predecessor) -> Sealed {
    let occurrence = occ_of(record);
    Sealed {
        occurrence,
        position: Position { queue: occurrence.queue, submission: record.accepted().submission, ordinal: occurrence.ordinal },
        predecessor,
        lifetime: root_key(record),
        offset_words: 0,
        accepted_use: AcceptedUse::First,
    }
}

fn entry_of(record: &dp::Record) -> Entry {
    Entry { occurrence: occ_of(record), route: Route::Mapped, veto: None }
}

/// Publishes the lifetimes, prepares and applies the one-entry submission.
fn bind(armed: &Arc<Armed>, record: &dp::Record, outer: &Outer) -> Submission {
    assert!(armed.publish_record(EPOCH_A, Some(record)));
    let shared = Shared::new(std::slice::from_ref(&record), outer);
    let mut submission = Submission::prepare(armed, &[entry_of(record)], &shared).unwrap();
    submission.apply(record.accepted().submission, &[], &shared);
    submission
}

const STAGES: [Use; 4] = [Use::Main, Use::Worker, Use::Admission, Use::Credit];

fn refusal_name(reason: Refusal) -> String {
    match reason {
        Refusal::Ue(_) => "clip_stamp_unmapped_entry".into(),
        Refusal::Stamp(reason) => reason.name().into(),
    }
}

fn fabricated(n: u64) -> dp::Lifetime {
    let begin = 0x4000 * n;
    let accepted = dp::Accepted { epoch: EPOCH_A, queue: crate::gpu::GFX, submission: 6, entry: 0 };
    dp::Lifetime {
        construction: dp::Construction { object: 100 + n, id: n, stamp_generation: n, route_generation: 40 + n, producer: 7 },
        bounds: begin..begin + 0x100,
        cursor: begin + 0x40,
        accepted: begin..begin + 0x40,
        first_use: accepted,
        lifecycle: Box::new([dp::Lifecycle::Construct]),
        producer_history: Ok(()),
        storage: 0,
    }
}

fn first_use() -> dp::Accepted {
    dp::Accepted { epoch: EPOCH_A, queue: crate::gpu::GFX, submission: 6, entry: 0 }
}

// ---------------------------------------------------------------------------
// Armed::publish

isolated!(ue_rec_publish_reads_the_lifetime_history, || {
    armed(|armed| {
        let record = set_pass(FIRST);
        assert!(armed.publish_record(EPOCH_A, Some(&record)));
        {
            let state = armed.state.lock();
            assert_eq!(state.history.len(), 1);
            assert_eq!(state.history[0].key, root_key(&record));
            assert!(!state.history[0].used.load(Acquire));
        }
        // The producer side already knows it: publishing again binds nothing twice.
        assert!(armed.publish_record(EPOCH_A, Some(&record)));
        assert_eq!(armed.state.lock().history.len(), 1);

        let mut grown = fabricated(2);
        grown.lifecycle = Box::new([dp::Lifecycle::Construct, dp::Lifecycle::Grow]);
        let mut reset = fabricated(3);
        reset.lifecycle = Box::new([dp::Lifecycle::Construct, dp::Lifecycle::Reset]);
        let mut conflict = fabricated(4);
        conflict.producer_history = Err(dp::Refusal::SharedWriter);
        let mut repeat = fabricated(5);
        repeat.first_use.submission = 5;
        let accepted = first_use();
        assert!(armed.publish_lifetimes(EPOCH_A, accepted, &[grown, reset, conflict, repeat]));
        let state = armed.state.lock();
        assert_eq!(state.history[1].failure(), Err(StampRefusal::Grown.into()));
        assert!(state.history[2].reset);
        assert_eq!(state.history[3].failure(), Err(StampRefusal::SharedWriter.into()));
        assert!(state.history[4].used.load(Acquire));
        drop(state);

        // A producer history that is not complete is lost history. Two lifetimes
        // claiming one generation are ambiguous.
        let mut lost = fabricated(6);
        lost.producer_history = Err(dp::Refusal::History);
        assert!(!armed.history_lost.load(Acquire));
        assert!(!armed.publish_lifetimes(EPOCH_A, accepted, &[lost]));
        assert!(armed.history_lost.load(Acquire));
        let mut twin = fabricated(2);
        twin.bounds = 0x9000..0x9100;
        twin.accepted = 0x9000..0x9040;
        twin.cursor = 0x9040;
        assert!(!armed.publish_lifetimes(EPOCH_A, accepted, &[twin]));
        assert_eq!(counter(armed, "ue_identity_ambiguous"), 1);
        // The wrong epoch publishes nothing.
        assert!(!armed.publish_record(EPOCH_A + 1, Some(&record)));
    });
});

// ---------------------------------------------------------------------------
// producer_complete

isolated!(ue_rec_producer_complete_needs_this_lifetimes_full_history, || {
    armed(|_| {
        let record = child_pass(FIRST);
        let outer = Outer(Vec::new());
        let one = [&record];
        let shared = Shared::new(&one, &outer);
        let occurrence = occ_of(&record);
        let root = root_key(&record);
        let child = key_of(&record.lifetimes()[1]);
        assert!(shared.producer_complete(occurrence, root));
        assert!(shared.producer_complete(occurrence, child));
        assert!(!shared.producer_complete(occurrence, Lifetime { construction: root.construction + 9, ..root }));
        assert!(!shared.producer_complete(occurrence, Lifetime { route_generation: 77, ..child }));
        assert!(!shared.producer_complete(Occurrence { ordinal: 4, original: 4, ..occurrence }, root));
        assert!(!shared.producer_complete(Occurrence { base: occurrence.base + 4, words: occurrence.words - 1, ..occurrence }, root));
    });
});

// ---------------------------------------------------------------------------
// content, check_content, read

isolated!(ue_rec_content_covers_the_accepted_words, || {
    armed(|_| {
        let record = set_pass(FIRST);
        let outer = Outer(Vec::new());
        let one = [&record];
        let shared = Shared::new(&one, &outer);
        let occurrence = occ_of(&record);
        let content = shared.content(occurrence).unwrap();
        assert_ne!(content.token, 0);
        assert_eq!(content.map_generation, MAP_GEN.load(Acquire));
        // No record for this entry, and a span that is not the record's accepted span.
        assert_eq!(shared.content(Occurrence { ordinal: 3, original: 3, ..occurrence }), Err(Cause::Snapshot.into()));
        assert_eq!(shared.content(Occurrence { words: occurrence.words - 1, ..occurrence }), Err(Cause::Identity.into()));
        // The entry holds words past what the pass consumed: the lease cannot vouch for them.
        let open = open_pair_pass(SECOND, CLOSED, 8, Ok(Vec::new())).finish();
        let held = [&open];
        let shared = Shared::new(&held, &outer);
        assert_eq!(shared.content(occ_of(&open)), Err(Cause::Snapshot.into()));
    });
});

isolated!(ue_rec_check_content_holds_one_lease, || {
    armed(|_| {
        let record = set_pass(FIRST);
        let other = set_pass(SECOND);
        let outer = Outer(Vec::new());
        let one = [&record];
        let shared = Shared::new(&one, &outer);
        let content = shared.content(occ_of(&record)).unwrap();
        assert_eq!(shared.check_content(content), Ok(()));
        assert_eq!(shared.check_content(Content { token: content.token ^ 2, ..content }), Err(Cause::Snapshot.into()));
        assert_eq!(shared.check_content(Content { map_generation: content.map_generation + 1, ..content }), Err(Cause::Snapshot.into()));
        let both = [&record, &other];
        let shared = Shared::new(&both, &outer);
        let foreign = shared.content(occ_of(&other)).unwrap();
        assert_ne!(foreign, content);
        assert_eq!(shared.check_content(foreign), Ok(()));
        assert_eq!(shared.check_content(content), Ok(()));
        // The mapping moved after the lease: the stamp's own mapping check refuses it.
        MAP_GEN.fetch_add(1, Release);
        assert_eq!(check_content(&shared, content), Err(StampRefusal::Mapping.into()));
        MAP_GEN.fetch_sub(1, Release);
    });
});

isolated!(ue_rec_read_gives_only_protected_game_words, || {
    armed(|_| {
        let record = pair_pass(FIRST, CLOSED);
        let other = set_pass(SECOND);
        let outer = Outer(Vec::new());
        let both = [&record, &other];
        let shared = Shared::new(&both, &outer);
        let content = shared.content(occ_of(&record)).unwrap();
        let mut stream = [0; 7];
        shared.read(content, FIRST.root, &mut stream).unwrap();
        assert_eq!(stream.to_vec(), [&FIRST.header(7)[..], &DRAW].concat());
        let mut pairs = [0; 14];
        shared.read(content, FIRST.table, &mut pairs).unwrap();
        assert_eq!(&pairs[12..], &[CLIP, CLOSED]);
        let life = &record.lifetimes()[0];
        let mut header = [0; 6];
        shared.read(content, life.construction.object, &mut header).unwrap();
        assert_eq!(header, [life.bounds.start as u32, 0, life.bounds.end as u32, 0, life.cursor as u32, 0]);
        // Past the stream, in another pass's storage, or under another pass's lease.
        let mut out = [0; 2];
        assert_eq!(shared.read(content, FIRST.root + 24, &mut out), Err(Cause::Snapshot.into()));
        assert_eq!(shared.read(content, FIRST.root - 4, &mut out), Err(Cause::Snapshot.into()));
        assert_eq!(shared.read(content, SECOND.root, &mut out), Err(Cause::Snapshot.into()));
        let foreign = shared.content(occ_of(&other)).unwrap();
        assert_eq!(shared.read(foreign, FIRST.root, &mut out), Err(Cause::Snapshot.into()));
        assert_eq!(shared.read(Content { token: 5, ..content }, FIRST.root, &mut out), Err(Cause::Snapshot.into()));
    });
});

// ---------------------------------------------------------------------------
// child

isolated!(ue_rec_child_is_the_reached_unique_indirect_call, || {
    armed(|_| {
        let record = child_pass(FIRST);
        let outer = Outer(Vec::new());
        let one = [&record];
        let shared = Shared::new(&one, &outer);
        let mut path = [0; MAX_DEPTH as usize];
        path[0] = FIRST.root + 28;
        let call = Call {
            occurrence: occ_of(&record),
            parent: None,
            path,
            depth: 1,
            base: FIRST.child_at(),
            words: 3,
        };
        let child = key_of(&record.lifetimes()[1]);
        assert_eq!(shared.child(call), Ok(child));
        assert_eq!(shared.child(Call { parent: Some(root_key(&record)), ..call }), Ok(child));
        assert_eq!(shared.child(Call { parent: Some(child), ..call }), Err(Cause::Identity.into()));
        assert_eq!(shared.child(Call { base: call.base + 4, ..call }), Err(Cause::Identity.into()));
        assert_eq!(shared.child(Call { words: 2, ..call }), Err(Cause::Identity.into()));
        assert_eq!(shared.child(Call { depth: 0, ..call }), Err(Cause::Identity.into()));
        let mut moved = path;
        moved[0] += 4;
        assert_eq!(shared.child(Call { path: moved, ..call }), Err(Cause::Identity.into()));
        let occurrence = Occurrence { ordinal: 2, original: 2, ..call.occurrence };
        assert_eq!(shared.child(Call { occurrence, ..call }), Err(Cause::Identity.into()));
    });
});

// ---------------------------------------------------------------------------
// inherited

isolated!(ue_rec_inherited_needs_a_predecessor_the_record_proves, || {
    armed(|_| {
        let record = set_pass(FIRST);
        let vetoed = write_pass(SECOND, Err(dp::Refusal::ShaderWrites));
        let outer = Outer(Vec::new());
        let both = [&record, &vetoed];
        let shared = Shared::new(&both, &outer);
        let own = shared.content(occ_of(&record)).unwrap();
        let foreign = shared.content(occ_of(&vetoed)).unwrap();
        assert_eq!(shared.inherited(occ_of(&record), own), Ok(()));
        // A source from another lease has no executed predecessor in this record.
        assert_eq!(shared.inherited(occ_of(&record), foreign), Err(Cause::Identity.into()));
        assert_eq!(shared.inherited(Occurrence { ordinal: 6, original: 6, ..occ_of(&record) }, own), Err(Cause::Snapshot.into()));
        assert_eq!(shared.inherited(Occurrence { words: 3, ..occ_of(&record) }, own), Err(Cause::Identity.into()));
        // The effects between source and use are the record's own veto.
        assert_eq!(shared.inherited(occ_of(&vetoed), foreign), Err(StampRefusal::ShaderWriteUnknown.into()));
    });
});

// ---------------------------------------------------------------------------
// pair_window

isolated!(ue_rec_pair_window_is_the_executed_header_and_table, || {
    armed(|_| {
        let record = pair_pass(FIRST, CLOSED);
        let other = pair_pass(SECOND, CLOSED);
        let outer = Outer(Vec::new());
        let both = [&record, &other];
        let shared = Shared::new(&both, &outer);
        let call = root_call(&record);
        let content = shared.content(call.occurrence).unwrap();
        let window = FIRST.table..FIRST.table + 56;
        assert_eq!(shared.pair_window(call, content, FIRST.root, window.clone()), Ok(()));
        let refused = Err(StampRefusal::BlockWindow.into());
        assert_eq!(shared.pair_window(call, content, FIRST.root + 4, window.clone()), refused);
        assert_eq!(shared.pair_window(call, content, FIRST.root, window.start + 8..window.end), refused);
        assert_eq!(shared.pair_window(call, content, FIRST.root, window.start..window.end - 8), refused);
        assert_eq!(shared.pair_window(Call { depth: 1, ..call }, content, FIRST.root, window.clone()), refused);
        let mut path = call.path;
        path[0] = 8;
        assert_eq!(shared.pair_window(Call { path, ..call }, content, FIRST.root, window.clone()), refused);
        // The other pass's occurrence under this lease is not this pass's header.
        assert_eq!(shared.pair_window(Call { occurrence: occ_of(&other), ..call }, content, FIRST.root, window.clone()), refused);
        let foreign = shared.content(occ_of(&other)).unwrap();
        assert_eq!(shared.pair_window(call, foreign, FIRST.root, window), refused);
    });
});

// ---------------------------------------------------------------------------
// pair_receipt and the encoder + 0xfc check

fn clip_pair(record: &dp::Record, word: u32) -> Pair {
    let who = if record.accepted().entry == 0 { FIRST } else { SECOND };
    Pair {
        occurrence: occ_of(record),
        path: [0; MAX_DEPTH as usize],
        depth: 0,
        lifetime: Some(root_key(record)),
        block: who.root,
        table: who.table,
        index: 6,
        register: CLIP,
        word,
    }
}

isolated!(ue_rec_pair_receipt_is_matched_once_with_its_cached_word, || {
    armed(|_| {
        let record = pair_pass(FIRST, CLOSED);
        let other = pair_pass(SECOND, OPEN2);
        let outer = Outer(Vec::new());
        let both = [&record, &other];
        let missing: Verdict<()> = Err(StampRefusal::PairUnreceipted.into());
        let shared = Shared::new(&both, &outer);
        let pair = clip_pair(&record, CLOSED);
        assert_eq!(shared.pair_receipt(pair), Ok(()));
        // One receipt serves one pair, once.
        assert_eq!(shared.pair_receipt(pair), missing);
        let shared = Shared::new(&both, &outer);
        assert_eq!(shared.pair_receipt(Pair { word: OPEN2, ..pair }), Err(StampRefusal::CachedWordDiffers.into()));
        assert_eq!(shared.pair_receipt(Pair { index: 5, ..pair }), missing);
        assert_eq!(shared.pair_receipt(Pair { table: pair.table + 8, ..pair }), missing);
        assert_eq!(shared.pair_receipt(Pair { lifetime: None, ..pair }), missing);
        assert_eq!(shared.pair_receipt(Pair { lifetime: Some(Lifetime { route_generation: 9, ..root_key(&record) }), ..pair }), missing);
        assert_eq!(shared.pair_receipt(Pair { depth: 1, ..pair }), missing);
        // The second pass keeps its own receipt, under its own encoder.
        assert_eq!(shared.pair_receipt(clip_pair(&other, OPEN2)), Ok(()));
        assert_eq!(shared.pair_receipt(Pair { occurrence: occ_of(&other), ..pair }), missing);

        // The cached word is read at encoder + 0xfc, from the same encoder the pass bound.
        let block = &record.blocks()[0];
        let life = &record.lifetimes()[0];
        let receipt = &block.setters[0];
        let encoder = record.capture().identity.encoder;
        assert_eq!(super::record::receipt_proof(receipt, block, life, encoder, &pair), Ok(()));
        let moved = dp::SetterReceipt { cached_address: receipt.cached_address + 4, ..clone_receipt(receipt) };
        assert_eq!(super::record::receipt_proof(&moved, block, life, encoder, &pair), missing);
        let other_encoder = dp::SetterReceipt { encoder: receipt.encoder + 0x100, cached_address: receipt.cached_address + 0x100, ..clone_receipt(receipt) };
        assert_eq!(super::record::receipt_proof(&other_encoder, block, life, encoder, &pair), missing);
        let stale = dp::SetterReceipt { cached_word: OPEN2, ..clone_receipt(receipt) };
        assert_eq!(super::record::receipt_proof(&stale, block, life, encoder, &pair), Err(StampRefusal::CachedWordDiffers.into()));
    });
});

fn clone_receipt(r: &dp::SetterReceipt) -> dp::SetterReceipt {
    dp::SetterReceipt {
        at: r.at, producer: r.producer, construction: r.construction, encoder: r.encoder, encoder_cb: r.encoder_cb,
        invocation: r.invocation, site: r.site, table: r.table, index: r.index, pair_address: r.pair_address,
        committed_pair: r.committed_pair, count_address: r.count_address, committed_count: r.committed_count,
        cached_address: r.cached_address, cached_word: r.cached_word,
    }
}

// ---------------------------------------------------------------------------
// use_veto

isolated!(ue_rec_use_veto_is_the_records_veto_at_this_draws_issue, || {
    armed(|_| {
        let writes = write_pass(FIRST, Ok(Vec::new()));
        let shader = write_pass(SECOND, Err(dp::Refusal::ShaderWrites));
        let child = child_pass(FIRST);
        let outer = Outer(Vec::new());
        let one = [&writes];
        let shared = Shared::new(&one, &outer);
        let (first, second) = (site(FIRST.root + 28), site(FIRST.root + 40));
        let occ = occ_of(&writes);
        assert_eq!(shared.use_veto_at(occ, first, Use::Main), Ok(()));
        assert_eq!(shared.use_veto_at(occ, second, Use::Main), Err(StampRefusal::MemoryWrite.into()));
        assert_eq!(shared.use_veto(occ, second.address, Use::Credit), Err(StampRefusal::MemoryWrite.into()));
        assert_eq!(shared.use_veto_at(occ, site(FIRST.root + 44), Use::Main), Err(Cause::Identity.into()));
        assert_eq!(shared.use_veto_at(occ, site(FIRST.root + 16), Use::Main), Err(Cause::Identity.into()));
        let one = [&shader];
        let shared = Shared::new(&one, &outer);
        let occ = occ_of(&shader);
        assert_eq!(shared.use_veto_at(occ, site(SECOND.root + 28), Use::Worker), Err(StampRefusal::ShaderWriteUnknown.into()));
        // A draw in an indirect buffer is named by its call path, not by its address.
        let one = [&child];
        let shared = Shared::new(&one, &outer);
        let occ = occ_of(&child);
        let mut path = [0; MAX_DEPTH as usize];
        path[0] = FIRST.root + 28;
        let inner = Site { address: FIRST.child_at(), depth: 1, path };
        assert_eq!(shared.use_veto_at(occ, inner, Use::Main), Ok(()));
        assert_eq!(shared.use_veto(occ, FIRST.child_at(), Use::Main), Err(Cause::Identity.into()));
        assert_eq!(shared.use_veto_at(occ, site(FIRST.root + 44), Use::Main), Ok(()));
    });
});

// ---------------------------------------------------------------------------
// check_use

isolated!(ue_rec_check_use_is_checked_at_every_stage_for_the_same_draw, || {
    armed(|armed| {
        let record = Arc::new(write_pass(FIRST, Ok(Vec::new())));
        let outer = Outer(vec![seal_of(&record, Predecessor::Start)]);
        // The pass's owner published it and its publish returned Ok: only then is a credit final.
        sw::publish_pass(Arc::clone(&record)).unwrap();
        assert!(sw::commit_pass(record.accepted()));
        let submission = bind(armed, &record, &outer);
        let one = [&*record];
        let shared = Shared::new(&one, &outer);
        let (first, second) = (site(FIRST.root + 28), site(FIRST.root + 40));
        for stage in STAGES {
            assert_eq!(submission.record.check_use_at(0, first, stage, &shared), Ok(()));
            assert_eq!(submission.record.check_use_at(0, second, stage, &shared), Err(StampRefusal::MemoryWrite.into()));
            assert_eq!(submission.word_at(0, first, stage, &shared), Ok(CLOSED));
            assert_eq!(submission.word_at(0, second, stage, &shared), Err(StampRefusal::MemoryWrite.into()));
            assert_eq!(submission.record.check_use_at(0, site(FIRST.root + 16), stage, &shared), Err(Cause::Identity.into()));
        }
        // An entry nothing bound.
        assert_eq!(submission.record.check_use_at(1, first, Use::Main, &shared), Err(Cause::Identity.into()));

        // A pass whose record could not be finished: its reason and unknown writes hold for the suffix.
        let words = [&SECOND.header(9000)[..], &DRAW].concat();
        let mut b = builder(SECOND, Spec::new(words, &viewport_pairs(), SECOND.root));
        let block = put(&mut b, SECOND, SECOND.root, &SECOND.header(9000));
        let window = dp::PairWindow {
            data_bounds: SECOND.table..SECOND.table + 9000 * 8,
            opened_before_setup: false,
            scope: dp::PairScope::Pass,
            storage: 1,
            committed_count: 9000,
        };
        assert_eq!(b.pair_window(block, window), Err(dp::Refusal::Budget));
        let failure = b.finish().err().unwrap();
        assert_eq!(failure.reason, dp::Refusal::Budget);
        let empty = Submission::prepare(armed, &[], &outer).unwrap();
        assert!(!armed.unknown_writes.load(Acquire));
        empty.record.refuse_pass(SECOND.entry, failure);
        let none = Shared::new(&[], &outer);
        for stage in STAGES {
            assert_eq!(empty.record.check_use_at(1, site(SECOND.root + 28), stage, &none), Err(Cause::Budget.into()));
            assert_eq!(empty.record.check_use_at(9, site(SECOND.root + 28), stage, &none), Err(Cause::Budget.into()));
        }
        assert!(armed.unknown_writes.load(Acquire));
        assert!(armed.possible_unlisted());
        assert_eq!(counter(armed, "ue_budget_exhausted"), 1);
        // Dependent uses of the earlier entry now carry the unknown writes.
        assert_eq!(submission.record.check_use_at(0, first, Use::Credit, &shared), Err(StampRefusal::WritesUnknown.into()));
    });
});

// ---------------------------------------------------------------------------
// Several passes open at once

isolated!(ue_rec_passes_interleave_and_stay_keyed_to_their_own_producer_and_encoder, || {
    armed(|armed| {
        // Both passes are open at the same time and finished out of order.
        let open = open_pair_pass(FIRST, CLOSED, 0, Ok(Vec::new()));
        let second = pair_pass(SECOND, OPEN2);
        let first = open.finish();
        let sealed = seal_of(&first, Predecessor::Start);
        let outer = Outer(vec![sealed, seal_of(&second, Predecessor::GameSerial(sealed.position))]);
        assert!(armed.publish_record(EPOCH_A, Some(&first)));
        assert!(armed.publish_record(EPOCH_A, Some(&second)));
        let both = [&first, &second];
        let shared = Shared::new(&both, &outer);
        let entries = [entry_of(&first), entry_of(&second)];
        let mut submission = Submission::prepare(armed, &entries, &shared).unwrap();
        submission.apply(6, &[], &shared);
        assert_eq!(submission.word_at(0, site(FIRST.root + 16), Use::Main, &shared), Ok(CLOSED));
        assert_eq!(submission.word_at(1, site(SECOND.root + 16), Use::Main, &shared), Ok(OPEN2));
        // Neither pass can use the other's lifetime, lease, draw or receipt.
        assert!(!shared.producer_complete(occ_of(&first), root_key(&second)));
        assert!(!shared.producer_complete(occ_of(&second), root_key(&first)));
        let lease_a = shared.content(occ_of(&first)).unwrap();
        let mut out = [0; 2];
        assert_eq!(shared.read(lease_a, SECOND.root, &mut out), Err(Cause::Snapshot.into()));
        assert_eq!(shared.use_veto_at(occ_of(&first), site(SECOND.root + 16), Use::Main), Err(Cause::Identity.into()));
        let crossed = Pair { occurrence: occ_of(&first), ..clip_pair(&second, OPEN2) };
        assert_eq!(shared.pair_receipt(crossed), Err(StampRefusal::PairUnreceipted.into()));
        assert_eq!(first.capture().identity.encoder, FIRST.encoder);
        assert_eq!(second.capture().identity.encoder, SECOND.encoder);
    });
});

// ---------------------------------------------------------------------------
// The record unarmed

isolated!(ue_rec_every_check_refuses_with_no_record, || {
    armed(|armed| {
        // Capture off: no builder, no record. With the capture on but nothing fed, there is none either.
        assert!(matches!(dp::arm(false, || panic!("capture"), || panic!("input")), Ok(None)));
        let outer = Outer(Vec::new());
        let shared = Shared::new(&[], &outer);
        let occurrence = Occurrence { epoch: EPOCH_A, queue: crate::gpu::GFX, original: 0, ordinal: 0, base: 0x1000, words: 7 };
        let life = Lifetime { object: 23, stamp_generation: 2, route_generation: 3, begin: 0x1000, end: 0x1100, cursor: 0x101c, construction: 1 };
        let content = Content { token: 3, map_generation: MAP_GEN.load(Acquire) };
        let call = Call { occurrence, parent: Some(life), path: [0; MAX_DEPTH as usize], depth: 0, base: 0x1000, words: 7 };
        let pair = Pair {
            occurrence, path: [0; MAX_DEPTH as usize], depth: 0, lifetime: Some(life), block: 0x1000, table: 0x3000,
            index: 6, register: CLIP, word: CLOSED,
        };
        assert!(!shared.producer_complete(occurrence, life));
        let names = [
            shared.content(occurrence).map(|_| ()),
            shared.check_content(content),
            shared.read(content, 0x1000, &mut [0; 2]),
            shared.child(call).map(|_| ()),
            shared.inherited(occurrence, content),
            shared.pair_window(call, content, 0x1000, 0x3000..0x3038),
            shared.pair_receipt(pair),
            shared.use_veto_at(occurrence, site(0x1010), Use::Main),
            shared.use_veto(occurrence, 0x1010, Use::Credit),
        ]
        .map(|verdict| refusal_name(verdict.unwrap_err()));
        assert_eq!(
            names[..7],
            [
                "clip_stamp_unmapped_entry", "clip_stamp_unmapped_entry", "clip_stamp_unmapped_entry",
                "clip_stamp_unmapped_entry", "clip_stamp_unmapped_entry", "clip_stamp_block_window",
                "clip_pair_unreceipted",
            ]
        );
        // Unproved shader writes or an incomplete write set: both are named in the ask.
        for name in &names[7..] {
            assert!(matches!(name.as_str(), "shader_write_unknown" | "clip_stamp_writes_unknown"), "{name}");
        }
        assert!(!armed.publish_record(EPOCH_A, None));
        assert!(armed.history_lost.load(Acquire));
    });
});

// ---------------------------------------------------------------------------
// Stamp off: work is counted, not output

isolated!(ue_rec_off_does_no_work_and_armed_does, || {
    armed(|armed| {
        let record = pair_pass(FIRST, CLOSED);
        let outer = Outer(vec![seal_of(&record, Predecessor::Start)]);
        let submission = bind(armed, &record, &outer);
        let one = [&record];
        let shared = Shared::new(&one, &outer);
        let occurrence = occ_of(&record);
        let content = shared.content(occurrence).unwrap();
        let call = root_call(&record);
        let pair = clip_pair(&record, CLOSED);
        let draw = site(FIRST.root + 16);
        let failure = dp::RefusedSuffix { from: 0, reason: dp::Refusal::Budget, writes: dp::Refusal::WritesUnknown };
        let hooks = |shared: &Shared<Outer>| {
            let mut sink = [0; 7];
            let mut results = vec![
                shared.content(occurrence).map(|_| ()),
                shared.check_content(content),
                shared.read(content, FIRST.root, &mut sink),
                shared.child(Call { depth: 1, ..call }).map(|_| ()),
                shared.inherited(occurrence, content),
                shared.pair_window(call, content, FIRST.root, FIRST.table..FIRST.table + 56),
                shared.pair_receipt(pair),
                shared.use_veto_at(occurrence, draw, Use::Main),
            ];
            results.push(if shared.producer_complete(occurrence, root_key(&record)) { Ok(()) } else { Err(Cause::History.into()) });
            results
        };
        let armed_results = hooks(&shared);
        assert!(armed_results.iter().filter(|result| result.is_ok()).count() >= 6);

        stop();
        WORK.with(|work| work.set([0; 8]));
        let shared = Shared::new(&one, &outer);
        let off = hooks(&shared);
        assert!(off.iter().all(|result| result.is_err()));
        assert!(!armed.publish_record(EPOCH_A, Some(&record)));
        assert!(!armed.publish_lifetimes(EPOCH_A, record.accepted(), record.lifetimes()));
        submission.record.refuse_pass(0, failure);
        assert_eq!(WORK.with(Cell::get), [0; 8]);
        assert!(!armed.history_lost.load(Acquire));

        // A later arm: a callback holding the old epoch's record does nothing.
        arm(EPOCH_A + 1, true);
        WORK.with(|work| work.set([0; 8]));
        let shared = Shared::new(&one, &outer);
        assert!(hooks(&shared).iter().all(|result| result.is_err()));
        assert_eq!(WORK.with(Cell::get), [0; 8]);

        // The control: armed again, the same record does its work.
        arm(EPOCH_A, true);
        WORK.with(|work| work.set([0; 8]));
        let shared = Shared::new(&one, &outer);
        assert!(hooks(&shared).iter().filter(|result| result.is_ok()).count() >= 6);
        let work = WORK.with(Cell::get);
        assert!(work[1] > 0 && work[2] > 0 && work[4] > 0, "{work:?}");
    });
});

// ---------------------------------------------------------------------------
// The connection to SW's registry (7B.41)

isolated!(ue_rec_sw_publish_binds_the_lifetimes_in_ue, || {
    armed(|_| {
        let current = report_epoch(EPOCH_A).unwrap();
        let record = Arc::new(set_pass(FIRST));
        assert!(current.state.lock().history.is_empty());
        // The pass reaches SW's registry: UE binds the same lifetimes at that setup bind.
        sw::publish_pass(Arc::clone(&record)).unwrap();
        {
            let state = current.state.lock();
            assert_eq!(state.history.len(), 1);
            assert_eq!(state.history[0].key, root_key(&record));
        }
        // SW's own lifetime publish may publish the same lifetime: nothing is bound twice.
        assert!(current.publish_record(EPOCH_A, Some(&record)));
        assert_eq!(current.state.lock().history.len(), 1);
    });
});

isolated!(ue_rec_shared_built_from_the_registry_drives_prepare_apply_and_word_at, || {
    armed(|_| {
        let current = report_epoch(EPOCH_A).unwrap();
        let record = Arc::new(pair_pass(FIRST, CLOSED));
        let outer = Outer(vec![seal_of(&record, Predecessor::Start)]);
        sw::publish_pass(Arc::clone(&record)).unwrap();
        // Shared is built from the registry's records and handed to every call; the outer proofs keep the seal.
        let held = sw::live_records(EPOCH_A);
        assert_eq!(held.len(), 1);
        let records: Vec<&dp::Record> = held.iter().map(|record| &**record).collect();
        let shared = Shared::new(&records, &outer);
        let mut submission = Submission::prepare(&current, &[entry_of(&record)], &shared).unwrap();
        submission.apply(6, &[], &shared);
        let draw = site(FIRST.root + 16);
        // Lookup and admission are provisional; final credit waits for the owner's commit.
        assert_eq!(submission.word_at(0, draw, Use::Main, &shared), Ok(CLOSED));
        assert_eq!(submission.word_at(0, draw, Use::Admission, &shared), Ok(CLOSED));
        assert_eq!(submission.word_at(0, draw, Use::Credit, &shared), Err(StampRefusal::PassUncommitted.into()));
        assert_eq!(submission.record.check_use_at(0, draw, Use::Credit, &shared), Err(StampRefusal::PassUncommitted.into()));
        assert!(sw::commit_pass(record.accepted()));
        assert_eq!(submission.word_at(0, draw, Use::Credit, &shared), Ok(CLOSED));
        assert_eq!(submission.lookup(0, draw, Use::Credit, &shared), Ok(1));
        // A withdrawal refuses every use by its name, and a later commit changes nothing.
        sw::retire_pass(record.accepted(), Some(StampRefusal::MemoryWrite));
        for stage in STAGES {
            assert_eq!(submission.word_at(0, draw, stage, &shared), Err(StampRefusal::MemoryWrite.into()));
            assert_eq!(submission.record.check_use_at(0, draw, stage, &shared), Err(StampRefusal::MemoryWrite.into()));
        }
        assert!(!sw::commit_pass(record.accepted()));
        assert_eq!(submission.word_at(0, draw, Use::Credit, &shared), Err(StampRefusal::MemoryWrite.into()));
        // Settled and gone: no record, no credit.
        sw::retire_pass(record.accepted(), None);
        assert!(sw::live_records(EPOCH_A).is_empty());
    });
});

isolated!(ue_rec_a_finished_pass_that_failed_refuses_the_submission_record_and_the_registry, || {
    armed(|_| {
        let current = report_epoch(EPOCH_A).unwrap();
        let outer = Outer(Vec::new());
        let words = [&SECOND.header(9000)[..], &DRAW].concat();
        let mut b = builder(SECOND, Spec::new(words, &viewport_pairs(), SECOND.root));
        let block = put(&mut b, SECOND, SECOND.root, &SECOND.header(9000));
        let window = dp::PairWindow {
            data_bounds: SECOND.table..SECOND.table + 9000 * 8,
            opened_before_setup: false,
            scope: dp::PairScope::Pass,
            storage: 1,
            committed_count: 9000,
        };
        assert_eq!(b.pair_window(block, window), Err(dp::Refusal::Budget));
        let failure = b.finish().err().unwrap();
        let none = Shared::new(&[], &outer);
        let submission = Submission::prepare(&current, &[], &outer).unwrap();
        let draw = site(SECOND.root + 28);
        assert_eq!(submission.record.check_use_at(1, draw, Use::Main, &none), Err(Cause::Identity.into()));
        assert!(!current.unknown_writes.load(Acquire));
        // finish() returned the suffix: the submission's record and the registry both refuse it.
        sw::publish_finished(Err((SECOND.cb, SECOND.accepted(), failure)), Some(&submission.record)).unwrap();
        for stage in STAGES {
            assert_eq!(submission.record.check_use_at(1, draw, stage, &none), Err(Cause::Budget.into()));
        }
        assert!(current.unknown_writes.load(Acquire));
        assert_eq!(counter(&current, "ue_budget_exhausted"), 1);
        assert_eq!(sw::pass_use(SECOND.accepted(), false), Err(StampRefusal::SwSubmitBudget));
        assert!(!sw::commit_pass(SECOND.accepted()));
    });
});

isolated!(ue_rec_credit_and_lookup_are_keyed_on_the_draws_site_not_its_address, || {
    armed(|_| {
        let current = report_epoch(EPOCH_A).unwrap();
        let record = Arc::new(child_pass(FIRST));
        let outer = Outer(vec![seal_of(&record, Predecessor::Start)]);
        sw::publish_pass(Arc::clone(&record)).unwrap();
        assert!(sw::commit_pass(record.accepted()));
        let held = sw::live_records(EPOCH_A);
        let records: Vec<&dp::Record> = held.iter().map(|record| &**record).collect();
        let shared = Shared::new(&records, &outer);
        let mut submission = Submission::prepare(&current, &[entry_of(&record)], &shared).unwrap();
        submission.apply(6, &[], &shared);
        let mut path = [0; MAX_DEPTH as usize];
        path[0] = FIRST.root + 28;
        let inner = Site { address: FIRST.child_at(), depth: 1, path };
        // The draw in the indirect buffer is named by its call path: the site finds it, its bare address does not.
        for stage in [Use::Main, Use::Credit] {
            assert_eq!(submission.record.check_use_at(0, inner, stage, &shared), Ok(()));
            assert_eq!(submission.record.check_use(0, FIRST.child_at(), stage, &shared), Err(Cause::Identity.into()));
        }
    });
});

isolated!(ue_rec_a_pass_open_at_submit_is_spot_pass_unclosed, || {
    armed(|_| {
        assert_eq!(super::record::convert(dp::Refusal::Unclosed), Refusal::Stamp(StampRefusal::SpotPassUnclosed));
        assert_eq!(super::record::convert(dp::Refusal::Unclosed).stamp().name(), "spot_pass_unclosed");
        // The ones the record cannot prove stay the missing history.
        assert_eq!(super::record::convert(dp::Refusal::Viewport), Refusal::Ue(Cause::History));
        assert_eq!(super::record::convert(dp::Refusal::Clear), Refusal::Ue(Cause::History));
        let current = report_epoch(EPOCH_A).unwrap();
        let outer = Outer(Vec::new());
        let none = Shared::new(&[], &outer);
        let submission = Submission::prepare(&current, &[], &outer).unwrap();
        let failure = dp::RefusedSuffix { from: 0, reason: dp::Refusal::Unclosed, writes: dp::Refusal::WritesUnknown };
        submission.record.refuse_pass(1, failure);
        assert_eq!(
            submission.record.check_use_at(1, site(0x1010), Use::Credit, &none),
            Err(StampRefusal::SpotPassUnclosed.into())
        );
    });
});
