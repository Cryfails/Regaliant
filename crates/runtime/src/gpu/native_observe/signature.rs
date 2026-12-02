use super::{Tag, U, code, emit, emit_history, id_epoch, now, timing, words};
use crate::gpu::shaders::{Local, Prepared, Translated};
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

const ENTRIES: usize = 16;
const SPEC_MAX: usize = 2048;
const KEY_MAX: usize = 40;

#[derive(Clone, Copy, Default)]
pub(in crate::gpu) struct Definition {
    id: u64,
    digest: [u64; 2],
}

impl Definition {
    pub(in crate::gpu) const UNKNOWN: Self = Self {
        id: 0,
        digest: [0; 2],
    };

    fn known(self, member: u64) -> bool {
        self.id != 0 && id_epoch(self.id) == id_epoch(member)
    }
}

#[derive(Clone, Copy)]
pub(in crate::gpu) struct Selection {
    pub(in crate::gpu) member: u64,
    pub(in crate::gpu) program: Definition,
}

impl Selection {
    pub(in crate::gpu) const UNKNOWN: Self = Self {
        member: 0,
        program: Definition::UNKNOWN,
    };
}

#[derive(Clone, Copy)]
struct Stream<const N: usize> {
    words: [u64; N],
    len: usize,
    overflow: bool,
}

impl<const N: usize> Stream<N> {
    const fn new() -> Self {
        Self {
            words: [0; N],
            len: 0,
            overflow: false,
        }
    }

    fn push(&mut self, word: u64) {
        if self.len == N {
            self.overflow = true;
        } else {
            self.words[self.len] = word;
            self.len += 1;
        }
    }

    fn add(&mut self, words: &[u64]) {
        for &word in words {
            self.push(word);
        }
    }

    fn get(&self) -> &[u64] {
        &self.words[..self.len]
    }
}

impl<const N: usize> Hasher for Stream<N> {
    fn write(&mut self, bytes: &[u8]) {
        self.push(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.push(u64::from_le_bytes(word));
        }
    }

    fn finish(&self) -> u64 {
        digest(self.get())[0]
    }
}

fn digest(words: &[u64]) -> [u64; 2] {
    let mut a = 0xcbf2_9ce4_8422_2325u64;
    let mut b = 0x9e37_79b9_7f4a_7c15u64;
    for &word in words {
        a = (a ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        b = (b ^ word)
            .rotate_left(27)
            .wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    [a, b]
}

#[derive(Clone, Copy)]
struct Entry<const N: usize> {
    kind: u64,
    key: Stream<N>,
    def: Definition,
}

struct Definitions<const N: usize> {
    slots: [Option<Entry<N>>; ENTRIES],
    next: usize,
}

impl<const N: usize> Definitions<N> {
    const fn new() -> Self {
        Self {
            slots: [None; ENTRIES],
            next: 0,
        }
    }

    fn get(
        &mut self,
        parent: u64,
        kind: u64,
        key: Stream<N>,
        canonical: impl FnOnce(&[u64]) -> [u64; 2],
        emit: impl FnOnce(&[u64]) -> u64,
    ) -> Definition {
        if key.overflow {
            super::definition_overflow();
            return Definition::UNKNOWN;
        }
        for entry in self.slots.iter().rev().flatten() {
            if entry.kind == kind && entry.def.known(parent) && entry.key.get() == key.get() {
                return entry.def;
            }
        }
        let def = Definition {
            id: emit(key.get()),
            digest: canonical(key.get()),
        };
        self.slots[self.next] = Some(Entry { kind, key, def });
        self.next = (self.next + 1) % ENTRIES;
        def
    }
}

struct StageEntry {
    stage: u64,
    code: u64,
    tr: Weak<Local<Translated>>,
    def: Definition,
}

struct Stages {
    entries: [Option<StageEntry>; ENTRIES],
    next: usize,
}

thread_local! {
    static DEFS: RefCell<Definitions<KEY_MAX>> = const { RefCell::new(Definitions::new()) };
    static SPEC: RefCell<Stages> = const { RefCell::new(Stages { entries: [const { None }; ENTRIES], next: 0 }) };
}

fn stage_definition(parent: u64, stage: u64, prep: &Prepared) -> Definition {
    SPEC.with(|slot| {
        let mut slot = slot.borrow_mut();
        for entry in slot.entries.iter().rev().flatten() {
            if entry.stage == stage
                && entry.code == prep.code_hash
                && entry.tr.as_ptr() == Arc::as_ptr(&prep.tr)
                && entry.def.known(parent)
            {
                return entry.def;
            }
        }
        let mut encoding = Stream::<SPEC_MAX>::new();
        encoding.add(&[stage, prep.code_hash, prep.tr.key]);
        prep.tr.spec.hash(&mut encoding);
        if encoding.overflow {
            super::definition_overflow();
            return Definition::UNKNOWN;
        }
        let values = encoding.get();
        let def = Definition {
            id: words(parent, code::words::STAGE_KEY, values),
            digest: digest(values),
        };
        let index = slot.next;
        slot.entries[index] = Some(StageEntry {
            stage,
            code: prep.code_hash,
            tr: Arc::downgrade(&prep.tr),
            def,
        });
        slot.next = (index + 1) % ENTRIES;
        def
    })
}

#[derive(Clone, Copy)]
pub(in crate::gpu) enum Stage<'a> {
    Absent,
    Guest(&'a Prepared),
    Generated(&'a [u64]),
}

/// Ordered stage presence and the pipeline fields that reached selection.
pub(in crate::gpu) fn program(
    parent: u64,
    stages: &[(u64, Stage<'_>)],
    pipeline: Option<&[u64]>,
) -> Definition {
    let Some(pipeline) = pipeline.filter(|_| parent != 0) else {
        return Definition::UNKNOWN;
    };
    let _excluded = timing::exclude();
    let pipe = definition(parent, code::words::PIPELINE_KEY, pipeline);
    if !pipe.known(parent) {
        return Definition::UNKNOWN;
    }
    let mut refs = Stream::<KEY_MAX>::new();
    let mut content = Stream::<KEY_MAX>::new();
    refs.push(stages.len() as u64);
    content.push(stages.len() as u64);
    for &(stage, input) in stages {
        let def = match input {
            Stage::Absent => Definition::UNKNOWN,
            Stage::Guest(prep) => stage_definition(parent, stage, prep),
            Stage::Generated(key) => definition(parent, code::words::GENERATED_STAGE, key),
        };
        let present = !matches!(input, Stage::Absent);
        if present && !def.known(parent) {
            return Definition::UNKNOWN;
        }
        refs.add(&[stage, def.id]);
        content.add(&[stage, u64::from(present), def.digest[0], def.digest[1]]);
    }
    refs.push(pipe.id);
    content.add(&pipe.digest);
    DEFS.with(|cache| {
        cache.borrow_mut().get(
            parent,
            code::words::PROGRAM,
            refs,
            |_| digest(content.get()),
            |v| words(parent, code::words::PROGRAM, v),
        )
    })
}

fn definition(parent: u64, kind: u64, values: &[u64]) -> Definition {
    let mut key = Stream::new();
    key.add(values);
    DEFS.with(|cache| {
        cache
            .borrow_mut()
            .get(parent, kind, key, digest, |v| words(parent, kind, v))
    })
}

pub(in crate::gpu) fn inherited(member: u64, previous: Selection) -> Definition {
    previous
        .program
        .known(member)
        .then_some(previous.program)
        .unwrap_or(Definition::UNKNOWN)
}

pub(in crate::gpu) fn member(
    member: u64,
    path: u64,
    program: Definition,
    previous: u64,
    slots: u64,
    empty: bool,
) {
    if member == 0 {
        return;
    }
    let _excluded = timing::exclude();
    let word = |known, value| if known { value } else { U };
    let complete = program.known(member);
    emit(
        Tag::Signature,
        member,
        [
            code::signature::PROGRAM,
            word(complete, program.id),
            word(complete, program.digest[0]),
            word(complete, program.digest[1]),
            u64::from(complete),
            U,
            path,
            U,
        ],
    );

    // Slot and Words children are the observed values. Storage generation or
    // content version can be missing. Treat the tuple as incomplete in that case.
    let inherited = if previous != 0 && id_epoch(previous) == id_epoch(member) {
        previous
    } else {
        U
    };
    let bound = if empty {
        definition(member, code::words::BOUND_SET, &[0])
    } else {
        Definition {
            id: words(member, code::words::BOUND_SET, &[member, inherited, slots]),
            digest: [U; 2],
        }
    };
    let complete = empty && bound.known(member);
    emit(
        Tag::Signature,
        member,
        [
            code::signature::BOUND,
            if bound.id == 0 { U } else { bound.id },
            word(complete, bound.digest[0]),
            word(complete, bound.digest[1]),
            u64::from(complete),
            slots,
            path,
            U,
        ],
    );
}

pub(in crate::gpu) fn inline(parent: u64, stage: u64, values: &[u32]) {
    if parent == 0 {
        return;
    }
    let _excluded = timing::exclude();
    let mut def = 0;
    for (index, chunk) in values.chunks(8).enumerate() {
        let mut packed = [U; 8];
        packed[..3].copy_from_slice(&[code::words::CONSTANTS, (index * 5) as u64, 5]);
        packed[3] = (stage << 32) | chunk.len() as u64;
        for (i, pair) in chunk.chunks(2).enumerate() {
            packed[4 + i] =
                u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32);
        }
        let id = emit(Tag::Words, if def == 0 { parent } else { def }, packed);
        if id == 0 {
            break;
        }
        if def == 0 {
            def = id;
        }
    }
}

/// Prices the same word streaming, cache lookup and digest code on fixed
/// input. No record emission or gameplay work is included in these samples.
pub(super) fn price() {
    const ROUNDS: u64 = 1024;
    const SLOTS: [u64; 4] = [1, 8, 32, 128];
    for component in [code::signature::PROGRAM, code::signature::BOUND] {
        for count in SLOTS {
            for changing in [false, true] {
                let mut cache = Definitions::<SPEC_MAX>::new();
                let encode = |variation: u64| {
                    let mut stream = Stream::new();
                    stream.push(component);
                    if component == code::signature::PROGRAM {
                        // Program kind, pipeline, stage and specialization words.
                        stream.add(&[3, 7, 13, 9, 19, 11, count, variation]);
                        for i in 0..count {
                            (i, i & 1, i.wrapping_mul(7)).hash(&mut stream);
                        }
                    } else {
                        for i in 0..count {
                            // Slot and view identity, generation, range, access, inline.
                            stream.add(&[
                                i << 16,
                                1,
                                i + variation,
                                i + 3,
                                0,
                                1,
                                16 * i,
                                16,
                                1,
                                i ^ variation,
                            ]);
                        }
                    }
                    stream
                };
                if !changing {
                    let _ = cache.get(1, component, encode(0), digest, |_| 1);
                }
                let start = now();
                for iteration in 1..=ROUNDS {
                    let v = if changing { iteration } else { 0 };
                    let key = std::hint::black_box(encode(v));
                    std::hint::black_box(cache.get(1, component, key, digest, |_| 1));
                }
                let end = now();
                let ticks = if start == 0 || end == 0 {
                    U
                } else {
                    end.checked_sub(start).unwrap_or(U)
                };
                emit_history(
                    Tag::Words,
                    0,
                    [
                        code::words::PRICE,
                        0,
                        5,
                        component,
                        count,
                        u64::from(changing),
                        ROUNDS,
                        ticks,
                    ],
                );
            }
        }
    }
}
