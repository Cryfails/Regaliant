use super::*;
use crate::hle::libs::agc::pm4_hdr;

const EPOCH_A: u64 = 731;
const CLOSED: u32 = 0x0400_0000;
const DRAW: [u32; 5] = [0xc003_2500, 0, 0, 0, 0];

struct Rig {
    base: u64,
    armed: Arc<Armed>,
}

fn rig(test: impl FnOnce(&Rig)) {
    crate::mem::np12_unarmed_fixture(|base, _| {
        arm(EPOCH_A, true);
        let armed = Armed::new(EPOCH_A).unwrap();
        test(&Rig { base, armed });
        stop();
    });
}

fn put(at: u64, words: &[u32]) {
    for (index, &word) in words.iter().enumerate() {
        unsafe {
            (at as *mut u32).add(index).write(word);
        }
    }
}

fn set(register: u32, word: u32) -> [u32; 3] {
    [pm4_hdr(op::SET_CONTEXT_REG, 2, false), register, word]
}

fn site(address: u64) -> Site {
    Site {
        address,
        depth: 0,
        path: [0; MAX_DEPTH as usize],
    }
}

fn status(submission: &Submission, ordinal: u32) -> Verdict<()> {
    struct Missing;
    impl Proofs for Missing {}
    submission.record.check_use(ordinal, 0, Use::Main, &Missing)
}

impl Rig {
    fn life(&self, slot: u64, backing: u64, words: &[u32], register: bool) -> Lifetime {
        let object = self.base + 0x100 + slot * 0x20;
        let begin = self.base + backing;
        let end = begin + 0x4800;
        let cursor = begin + words.len() as u64 * 4;
        let mut header = [0; 6];
        for (i, value) in [begin, end, cursor].into_iter().enumerate() {
            header[i * 2] = value as u32;
            header[i * 2 + 1] = (value >> 32) as u32;
        }
        put(object, &header);
        put(begin, words);
        let life = Lifetime {
            object,
            stamp_generation: slot + 1,
            route_generation: slot + 40,
            begin,
            end,
            cursor,
            construction: slot * 3 + 1,
        };
        if register {
            assert!(self.armed.publish(EPOCH_A, Lifecycle::Construct(life)));
        }
        life
    }

    fn prepare(&self, entry: Entry, facts: &Facts) -> Submission {
        Submission::prepare(&self.armed, &[entry], facts).unwrap()
    }

    fn counter(&self, name: &str) -> u64 {
        let mut row = String::new();
        append_row(&mut row, &self.armed, EPOCH_A, 1);
        row.split_ascii_whitespace()
            .find_map(|word| word.strip_prefix(name)?.strip_prefix('=')?.parse().ok())
            .unwrap()
    }
}

fn entry(life: Lifetime, route: Route) -> Entry {
    Entry {
        occurrence: Occurrence {
            epoch: EPOCH_A,
            queue: crate::gpu::GFX,
            original: 0,
            ordinal: 0,
            base: life.begin,
            words: ((life.cursor - life.begin) / 4) as u32,
        },
        route,
        veto: None,
    }
}

fn seal(
    entry: Entry,
    lifetime: Lifetime,
    sequence: u64,
    predecessor: Predecessor,
    accepted_use: AcceptedUse,
) -> Sealed {
    let occurrence = entry.occurrence;
    Sealed {
        occurrence,
        lifetime,
        predecessor,
        accepted_use,
        offset_words: 0,
        position: Position {
            queue: occurrence.queue,
            submission: sequence,
            ordinal: occurrence.ordinal,
        },
    }
}

struct Facts {
    seals: Vec<Sealed>,
    content: Cell<Verdict<()>>,
    copied: Cell<usize>,
    child: Option<(u64, Lifetime)>,
    receipt: Option<Pair>,
    used_receipt: Cell<bool>,
}

impl Facts {
    fn new(seals: Vec<Sealed>) -> Self {
        Self {
            seals,
            content: Cell::new(Ok(())),
            copied: Cell::new(0),
            child: None,
            receipt: None,
            used_receipt: Cell::new(false),
        }
    }
}

impl Proofs for Facts {
    fn seal(&self, occurrence: Occurrence, sequence: u64) -> Verdict<Sealed> {
        self.seals
            .iter()
            .copied()
            .find(|seal| {
                seal.position.submission == sequence && seal.position.ordinal == occurrence.ordinal
            })
            .ok_or(Cause::Identity.into())
    }
    fn producer_complete(&self, _: Occurrence, _: Lifetime) -> bool {
        true
    }
    fn content(&self, _: Occurrence) -> Verdict<Content> {
        self.content.get()?;
        Ok(Content {
            token: 1,
            map_generation: MAP_GEN.load(Acquire),
        })
    }
    fn check_content(&self, _: Content) -> Verdict<()> {
        self.content.get()
    }
    fn read(&self, content: Content, at: u64, out: &mut [u32]) -> Verdict<()> {
        self.content.get()?;
        self.copied.set(self.copied.get() + out.len());
        read_words(at, out, content.map_generation)?;
        Ok(())
    }
    fn child(&self, call: Call) -> Verdict<Lifetime> {
        let (parent, lifetime) = self.child.ok_or(Cause::Identity)?;
        if call.depth != 1 || call.path[0] != parent || call.base != lifetime.begin {
            return Err(Cause::Identity.into());
        }
        Ok(lifetime)
    }
    fn pair_window(&self, _: Call, _: Content, _: u64, _: Range<u64>) -> Verdict<()> {
        Ok(())
    }
    fn pair_receipt(&self, pair: Pair) -> Verdict<()> {
        let expected = self.receipt.ok_or(StampRefusal::PairUnreceipted)?;
        if expected
            == (Pair {
                word: expected.word,
                ..pair
            })
            && expected.word != pair.word
        {
            return Err(StampRefusal::CachedWordDiffers.into());
        }
        if pair != expected || self.used_receipt.replace(true) {
            return Err(StampRefusal::PairUnreceipted.into());
        }
        Ok(())
    }
    fn receipts_complete(&self, _: Call) -> Verdict<()> {
        Ok(())
    }
    fn use_veto(&self, _: Occurrence, _: u64, _: Use) -> Verdict<()> {
        Ok(())
    }
}

#[test]
fn ue_regression_claim_order() {
    rig(|rig| {
        let life = rig.life(
            1,
            0x1000,
            &[set(0x204, CLOSED).as_slice(), &DRAW].concat(),
            true,
        );
        let mapped = entry(life, Route::Mapped);
        let slotless = entry(life, Route::Slotless);
        let first = seal(mapped, life, 1, Predecessor::Start, AcceptedUse::First);
        let repeat = seal(
            slotless,
            life,
            2,
            Predecessor::GameSerial(first.position),
            AcceptedUse::Repeat,
        );
        let facts = Facts::new(vec![first, repeat]);
        let mut later = rig.prepare(slotless, &facts);
        let mut first = rig.prepare(mapped, &facts);
        first.apply(1, &[], &facts);
        assert_eq!(
            first.word_at(0, site(life.begin + 12), Use::Main, &facts),
            Ok(CLOSED)
        );
        assert!(rig.armed.publish(EPOCH_A, Lifecycle::Reset(life)));
        later.apply(2, &[], &facts);
        assert_eq!(status(&later, 0), Err(StampRefusal::Resubmitted.into()));
    });
}

#[test]
fn ue_regression_retired_duplicate_and_slotless_game_words() {
    rig(|rig| {
        let old = rig.life(1, 0x1000, &DRAW, true);
        assert!(rig.armed.publish(
            EPOCH_A,
            Lifecycle::Retire {
                lifetime: old,
                witness: old.construction + 1
            }
        ));
        let words = [set(0x204, CLOSED).as_slice(), &set(0x205, 0), &DRAW].concat();
        let reused = rig.life(2, 0x1000, &words, true);
        let raw = rig.life(3, 0x6000, &words, true);
        let one = entry(reused, Route::Duplicate);
        let two = entry(raw, Route::Slotless);
        let first = seal(one, reused, 1, Predecessor::Start, AcceptedUse::First);
        let second = seal(
            two,
            raw,
            2,
            Predecessor::GameSerial(first.position),
            AcceptedUse::First,
        );
        let facts = Facts::new(vec![first, second]);
        for (sequence, candidate, life) in [(1, one, reused), (2, two, raw)] {
            let mut submission = rig.prepare(candidate, &facts);
            submission.apply(sequence, &[], &facts);
            assert_eq!(
                submission.word_at(0, site(life.begin + 24), Use::Main, &facts),
                Ok(CLOSED)
            );
        }
        assert_eq!(rig.counter("ue_duplicate_bound"), 1);
        assert_eq!(rig.counter("ue_slotless_bound"), 1);
        assert_eq!(rig.counter("ue_origin_unknown"), 1);
    });
}

#[test]
fn ue_regression_ambiguous_identity_and_lost_history() {
    for mode in 0..4 {
        rig(|rig| {
            let words = [set(0x204, CLOSED).as_slice(), &DRAW].concat();
            if mode == 0 {
                rig.life(1, 0x1000, &words, true);
            }
            let life = rig.life(2, 0x1000, &words, mode != 2);
            let mut entry = entry(
                life,
                if mode == 0 {
                    Route::Duplicate
                } else {
                    Route::Slotless
                },
            );
            if mode == 1 {
                entry.occurrence.base += 12;
                entry.occurrence.words -= 3;
            }
            let mut witness = seal(entry, life, 1, Predecessor::Start, AcceptedUse::First);
            if mode == 3 {
                witness.occurrence.original = 1;
            }
            let facts = Facts::new(vec![witness]);
            let mut submission = rig.prepare(entry, &facts);
            submission.apply(1, &[], &facts);
            assert_eq!(
                status(&submission, 0),
                Err(if mode == 2 {
                    Cause::History
                } else {
                    Cause::Identity
                }
                .into())
            );
        });
    }
}

#[test]
fn ue_regression_filtered_occurrences_and_unproven_predecessor() {
    rig(|rig| {
        let words = [set(0x204, CLOSED).as_slice(), &DRAW].concat();
        let first = rig.life(1, 0x1000, &words, true);
        let second = rig.life(2, 0x6000, &words, true);
        let mut a = entry(first, Route::Mapped);
        let mut b = entry(second, Route::Slotless);
        a.occurrence.original = 1;
        b.occurrence.original = 3;
        b.occurrence.ordinal = 1;
        let first_seal = seal(a, first, 9, Predecessor::Start, AcceptedUse::First);
        let second_seal = seal(
            b,
            second,
            9,
            Predecessor::GameSerial(first_seal.position),
            AcceptedUse::First,
        );
        let facts = Facts::new(vec![first_seal, second_seal]);
        let mut submissions = Submission::prepare(&rig.armed, &[a, b], &facts).unwrap();
        submissions.apply(9, &[], &facts);
        assert_eq!(
            submissions.word_at(1, site(second.begin + 12), Use::Main, &facts),
            Ok(CLOSED)
        );
    });
    rig(|rig| {
        let life = rig.life(1, 0x1000, &DRAW, true);
        let entry = entry(life, Route::Slotless);
        let prior = Position {
            queue: entry.occurrence.queue,
            submission: 2,
            ordinal: 0,
        };
        let later = seal(
            entry,
            life,
            1,
            Predecessor::GameSerial(prior),
            AcceptedUse::Unknown,
        );
        let first = seal(entry, life, 2, Predecessor::Start, AcceptedUse::First);
        let facts = Facts::new(vec![later, first]);
        let mut submission = rig.prepare(entry, &facts);
        submission.apply(1, &[], &facts);
        assert_eq!(status(&submission, 0), Err(Cause::Identity.into()));
        let mut submission = rig.prepare(entry, &facts);
        submission.apply(2, &[], &facts);
        assert_eq!(status(&submission, 0), Err(Cause::History.into()));
    });
}

#[test]
fn ue_regression_child_and_exact_pair_receipt() {
    for mode in 0..5 {
        rig(|rig| {
            let table = rig.base + 0xc000;
            let load = [
                pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false),
                table as u32,
                (table >> 32) as u32,
                1,
            ];
            put(table, &[u32::from(CLIP_REGISTER), CLOSED]);
            let child = rig.life(2, 0x6000, &load, true);
            let target = child.begin + if mode == 4 { 4 } else { 0 };
            let jump = [
                pm4_hdr(op::INDIRECT_BUFFER, 3, false),
                target as u32,
                (target >> 32) as u32,
                4,
            ];
            let root = rig.life(1, 0x1000, &[jump.as_slice(), &DRAW].concat(), true);
            let entry = entry(root, Route::Mapped);
            let mut facts = Facts::new(vec![seal(
                entry,
                root,
                1,
                Predecessor::Start,
                AcceptedUse::First,
            )]);
            facts.child = Some((root.begin, child));
            if mode == 1 {
                assert!(rig.armed.publish(
                    EPOCH_A,
                    Lifecycle::Failure(child, StampRefusal::SharedWriter)
                ));
            }
            let mut path = [0; MAX_DEPTH as usize];
            path[0] = root.begin;
            facts.receipt = Some(Pair {
                occurrence: entry.occurrence,
                path,
                depth: 1,
                lifetime: Some(child),
                block: child.begin,
                table,
                index: if mode == 2 { 1 } else { 0 },
                register: u32::from(CLIP_REGISTER),
                word: if mode == 3 { 0 } else { CLOSED },
            });
            let mut submission = rig.prepare(entry, &facts);
            assert!(!facts.used_receipt.get());
            submission.apply(1, &[], &facts);
            let result = submission.word_at(0, site(root.begin + 16), Use::Main, &facts);
            assert_eq!(
                result,
                match mode {
                    0 => Ok(CLOSED),
                    1 => Err(StampRefusal::SharedWriter.into()),
                    2 => Err(StampRefusal::PairUnreceipted.into()),
                    3 => Err(StampRefusal::CachedWordDiffers.into()),
                    _ => Err(Cause::Identity.into()),
                }
            );
            if mode == 0 {
                put(child.begin + 12, &[0]);
                put(child.begin + 12, &[1]);
                put(table + 4, &[0]);
                put(table + 4, &[CLOSED]);
                facts
                    .content
                    .set(Err(StampRefusal::PairChangedAtUse.into()));
                assert_eq!(
                    submission.word_at(0, site(root.begin + 16), Use::Worker, &facts),
                    Err(StampRefusal::PairChangedAtUse.into())
                );
            }
        });
    }
}

#[test]
fn ue_regression_late_refusal_shadows() {
    for mode in 0..3 {
        rig(|rig| {
            let later = rig.life(
                2,
                0x6000,
                &[set(0x204, CLOSED).as_slice(), &DRAW].concat(),
                true,
            );
            let destination = if mode == 0 {
                later.begin + 8
            } else {
                rig.base + 0xc000
            };
            let write = [
                pm4_hdr(op::WRITE_DATA, 4, false),
                1 << 8,
                destination as u32,
                (destination >> 32) as u32,
                0,
            ];
            let mut words = write.to_vec();
            if mode == 2 {
                words.push(pm4_hdr(op::NOP, 3, false));
            }
            let first = rig.life(1, 0x1000, &words, true);
            let a = entry(first, Route::Slotless);
            let b = entry(later, Route::Mapped);
            let mut one = seal(a, first, 1, Predecessor::Start, AcceptedUse::First);
            one.offset_words = 1;
            let two = seal(
                b,
                later,
                2,
                Predecessor::GameSerial(one.position),
                AcceptedUse::First,
            );
            let facts = Facts::new(vec![one, two]);
            let mut refused = rig.prepare(a, &facts);
            refused.apply(1, &[], &facts);
            assert_eq!(status(&refused, 0), Err(Cause::Identity.into()));
            let mut next = rig.prepare(b, &facts);
            next.apply(2, &[], &facts);
            assert_eq!(
                next.word_at(0, site(later.begin + 12), Use::Credit, &facts),
                match mode {
                    0 => Err(StampRefusal::MemoryWrite.into()),
                    1 => Ok(CLOSED),
                    _ => Err(StampRefusal::WritesUnknown.into()),
                }
            );
        });
    }
}

#[test]
fn ue_regression_compute_does_not_establish_graphics_clip() {
    rig(|rig| {
        let life = rig.life(
            1,
            0x1000,
            &[set(0x204, CLOSED).as_slice(), &DRAW].concat(),
            true,
        );
        let mut entry = entry(life, Route::Mapped);
        entry.occurrence.queue = crate::gpu::GFX ^ 1;
        let facts = Facts::new(vec![seal(
            entry,
            life,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut submission = rig.prepare(entry, &facts);
        submission.apply(1, &[], &facts);
        assert_eq!(status(&submission, 0), Err(StampRefusal::Unapplied.into()));
        assert!(matches!(
            rig.armed.state.lock().value,
            Value::Unknown(Refusal::Stamp(StampRefusal::Unseeded))
        ));
    });
}

#[test]
fn ue_regression_every_use() {
    rig(|rig| {
        let life = rig.life(
            1,
            0x1000,
            &[set(0x204, CLOSED).as_slice(), &DRAW].concat(),
            true,
        );
        let entry = entry(life, Route::Mapped);
        let facts = Facts::new(vec![seal(
            entry,
            life,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut submission = rig.prepare(entry, &facts);
        submission.apply(1, &[], &facts);
        let draw = site(life.begin + 12);
        assert_eq!(submission.word_at(0, draw, Use::Main, &facts), Ok(CLOSED));
        put(life.begin + 8, &[0]);
        put(life.begin + 8, &[CLOSED]);
        facts.content.set(Err(StampRefusal::StreamChanged.into()));
        for stage in [Use::Main, Use::Worker, Use::Admission, Use::Credit] {
            assert_eq!(
                submission.record.check_use(0, draw.address, stage, &facts),
                Err(StampRefusal::StreamChanged.into())
            );
            assert_eq!(
                submission.word_at(0, draw, stage, &facts),
                Err(StampRefusal::StreamChanged.into())
            );
        }
        facts.content.set(Err(Cause::Snapshot.into()));
        assert_eq!(
            submission.word_at(0, draw, Use::Credit, &facts),
            Err(Cause::Snapshot.into())
        );
        facts.content.set(Err(StampRefusal::Mapping.into()));
        assert_eq!(
            submission.word_at(0, draw, Use::Worker, &facts),
            Err(StampRefusal::Mapping.into())
        );
    });
}

#[test]
fn ue_regression_producer_history() {
    rig(|rig| {
        let first = rig.life(1, 0x1000, &DRAW, true);
        let collision = rig.life(2, 0x1000, &DRAW, true);
        assert!(rig.armed.publish(EPOCH_A, Lifecycle::Conflict(collision)));
        let entry = entry(collision, Route::Duplicate);
        let facts = Facts::new(vec![seal(
            entry,
            collision,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut submission = rig.prepare(entry, &facts);
        submission.apply(1, &[], &facts);
        assert_eq!(
            status(&submission, 0),
            Err(StampRefusal::SharedWriter.into())
        );
        assert!(rig.armed.publish(
            EPOCH_A,
            Lifecycle::Retire {
                lifetime: first,
                witness: first.construction + 1
            }
        ));
        assert!(rig.armed.publish(EPOCH_A, Lifecycle::Reset(collision)));
        assert_eq!(
            rig.armed.state.lock().history[1].failure(),
            Err(StampRefusal::SharedWriter.into())
        );
    });
}

#[test]
fn ue_regression_submit_bound() {
    rig(|rig| {
        let mut words = vec![0; WORDS_MAX - 6];
        words[0] = pm4_hdr(op::NOP, words.len() as u32 - 1, false);
        let life = rig.life(1, 0x1000, &words, true);
        let entry = entry(life, Route::Mapped);
        let facts = Facts::new(vec![seal(
            entry,
            life,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut exact = rig.prepare(entry, &facts);
        exact.apply(1, &[], &facts);
        assert_eq!(exact.record.check_use(0, 0, Use::Credit, &facts), Ok(()));
        assert_eq!(facts.copied.get(), WORDS_MAX);
        let mut over = rig.prepare(entry, &facts);
        over.apply(
            2,
            &[Walk {
                ordinal: 0,
                begin: life.begin,
                end: life.cursor,
            }; VISITS_MAX],
            &facts,
        );
        assert_eq!(over.values.len(), 0);
        assert_eq!(status(&over, 0), Err(Cause::Budget.into()));
        assert_eq!(status(&over, u32::MAX), Err(Cause::Budget.into()));
        assert_eq!(rig.counter("ue_budget_exhausted"), 1);
        assert_eq!(rig.counter("ue_shadow_unknown"), 1);
    });
    rig(|rig| {
        let life = rig.life(1, 0x1000, &DRAW, true);
        let entry = entry(life, Route::Mapped);
        let facts = Facts::new(vec![seal(
            entry,
            life,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut submission = rig.prepare(entry, &facts);
        let lock = rig.armed.state.lock();
        submission.apply(1, &[], &facts);
        assert_eq!(status(&submission, 0), Err(Cause::Contended.into()));
        assert_eq!(rig.counter("ue_contended"), 1);
        assert!(rig.armed.possible_unlisted());
        drop(lock);
        let huge = vec![entry; ENTRIES_MAX + 1];
        let submission = Submission::prepare(&rig.armed, &huge, &facts).unwrap();
        assert!(submission.plans.is_empty());
        assert_eq!(status(&submission, 32), Err(Cause::Budget.into()));
    });
}

#[test]
fn ue_regression_off_work() {
    rig(|rig| {
        let life = rig.life(
            1,
            0x1000,
            &[set(0x204, CLOSED).as_slice(), &DRAW].concat(),
            true,
        );
        let entry = entry(life, Route::Mapped);
        let facts = Facts::new(vec![seal(
            entry,
            life,
            1,
            Predecessor::Start,
            AcceptedUse::First,
        )]);
        let mut stale = rig.prepare(entry, &facts);
        stop();
        WORK.with(|work| work.set([0; 8]));
        assert!(Armed::new(0).is_none());
        assert!(!rig.armed.publish(0, Lifecycle::Construct(life)));
        assert!(Submission::prepare(&rig.armed, &[entry], &facts).is_none());
        stale.apply(1, &[], &facts);
        assert_eq!(status(&stale, 0), Err(StampRefusal::Unapplied.into()));
        assert_eq!(WORK.with(Cell::get), [0; 8]);
        arm(EPOCH_A + 1, true);
        assert_eq!(WORK.with(Cell::get), [0, 0, 0, 1, 0, 0, 0, 0]);
        WORK.set([0; 8]);
        assert!(!rig.armed.publish(EPOCH_A, Lifecycle::Conflict(life)));
        stale.apply(1, &[], &facts);
        assert_eq!(WORK.with(Cell::get), [0; 8]);
        arm(EPOCH_A, true);
        let fresh = Armed::new(EPOCH_A).unwrap();
        assert!(fresh.publish(EPOCH_A, Lifecycle::Construct(life)));
        let mut submission = Submission::prepare(&fresh, &[entry], &facts).unwrap();
        submission.apply(1, &[], &facts);
        assert_eq!(
            submission.word_at(0, site(life.begin + 12), Use::Main, &facts),
            Ok(CLOSED)
        );
        assert!(WORK.with(Cell::get).into_iter().all(|count| count > 0));
    });
}
