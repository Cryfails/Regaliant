use super::{code, emit, now, words, Tag, U};
use crate::gpu::core2::rcsc::{C_DESC, C_HAZARD, C_IND, C_MEM, C_SHADER, C_TRACK};
use std::cell::RefCell;

const CLASSES: [u8; 7] = [C_IND, C_SHADER, C_MEM, C_HAZARD, C_DESC, C_TRACK, u8::MAX];
const UNATTRIBUTED: u8 = u8::MAX;

#[derive(Clone, Copy, Default)]
struct Total {
    raw: u64,
    excluded: u64,
    reads: u64,
}

struct State {
    packet: u64,
    member: u64,
    ordinal: u64,
    attempt: u64,
    kind: u64,
    last: u64,
    reads: u64,
    all_reads: u64,
    excluded: u64,
    suspended_at: u64,
    suspend_depth: u32,
    shared: bool,
    reliable: bool,
    totals: [Total; CLASSES.len()],
}

impl State {
    fn elapsed(&mut self, start: u64, end: u64) -> u64 {
        if start == 0 || end == 0 || end < start {
            self.reliable = false;
        }
        end.saturating_sub(start)
    }

    fn close(&mut self, class: u8, tick: u64) {
        self.reads += 1;
        self.all_reads += 1;
        let raw = self.elapsed(self.last, tick);
        if let Some(i) = CLASSES.iter().position(|&c| c == class) {
            self.totals[i].raw += raw;
            self.totals[i].excluded += self.excluded.min(raw);
            self.totals[i].reads += self.reads;
        }
        self.excluded = 0;
        self.reads = 0;
        self.last = tick;
    }

    fn suspend(&mut self) {
        if self.suspend_depth == 0 {
            self.suspended_at = now();
            self.reads += 1;
            self.all_reads += 1;
        }
        self.suspend_depth += 1;
    }

    fn resume(&mut self) {
        self.suspend_depth -= 1;
        if self.suspend_depth == 0 {
            let stopped = self.elapsed(self.suspended_at, now());
            self.excluded += stopped;
            self.reads += 1;
            self.all_reads += 1;
        }
    }

    fn emit(self) {
        let parent = if self.member == 0 { self.packet } else { self.member };
        words(parent, code::words::TIMING_CLOCKS, &[self.all_reads, self.ordinal]);
        for (class, t) in CLASSES.into_iter().zip(self.totals) {
            if t.raw == 0 && self.reliable {
                continue;
            }
            let disposition = if !self.reliable || class == UNATTRIBUTED {
                code::disposition::UNPROVEN
            } else if self.shared {
                code::disposition::CONDITIONAL
            } else {
                code::disposition::OBSERVED
            };
            let class = if class == UNATTRIBUTED { U } else { class.into() };
            let row = emit(Tag::Class, parent, [self.kind, class, t.raw - t.excluded, t.reads, parent, disposition, U, U]);
            if row != 0 {
                words(row, code::words::TIMING, &[t.raw, t.excluded, self.attempt, self.ordinal]);
            }
        }
    }
}

thread_local! {
    static ACTIVE: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Independent of the normal profiler and its sampling gates.
pub(in crate::gpu) struct Timer {
    previous: Option<State>,
}

impl Timer {
    pub(in crate::gpu) fn begin(packet: u64, kind: u64, ordinal: u64, shared: bool) -> Option<Self> {
        if packet == 0 || !matches!(kind, code::kind::DRAW | code::kind::DISPATCH) {
            return None;
        }
        Some(ACTIVE.with(|slot| {
            let mut slot = slot.borrow_mut();
            if let Some(state) = slot.as_mut() {
                state.suspend();
            }
            let last = now();
            let previous = slot.replace(State {
                packet, member: 0, ordinal, attempt: U, kind, last, reads: 1, all_reads: 1, excluded: 0, suspended_at: 0,
                suspend_depth: 0, shared, reliable: last != 0, totals: [Total::default(); CLASSES.len()],
            });
            Self { previous }
        }))
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let state = ACTIVE.with(|slot| slot.borrow_mut().take());
        if let Some(mut state) = state {
            state.close(UNATTRIBUTED, now());
            state.emit();
        }
        ACTIVE.with(|slot| {
            let mut previous = self.previous.take();
            if let Some(state) = &mut previous {
                state.resume();
            }
            slot.replace(previous);
        });
    }
}

pub(in crate::gpu) fn kind() -> u64 {
    ACTIVE.with(|slot| slot.borrow().as_ref().map_or(U, |state| state.kind))
}

pub(in crate::gpu) fn member(row: u64, attempt: u64) {
    if row == 0 {
        return;
    }
    ACTIVE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut().filter(|s| !s.shared && (s.attempt == U || attempt != U)) {
            state.member = row;
            state.attempt = attempt;
        }
    });
}

pub(in crate::gpu) fn mark(class: u8) {
    ACTIVE.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut().filter(|s| s.suspend_depth == 0) {
            state.close(class, now());
        }
    });
}

pub(in crate::gpu) fn mark_if_enabled(class: u8) {
    if super::history(super::group::LOWER) {
        mark(class);
    }
}

pub(in crate::gpu) fn unattributed() {
    mark_if_enabled(UNATTRIBUTED);
}

pub(in crate::gpu) struct Exclusion;

impl Drop for Exclusion {
    fn drop(&mut self) {
        ACTIVE.with(|slot| {
            if let Some(state) = slot.borrow_mut().as_mut() {
                state.resume();
            }
        });
    }
}

pub(in crate::gpu) fn exclude() -> Option<Exclusion> {
    ACTIVE.with(|slot| {
        let mut slot = slot.borrow_mut();
        slot.as_mut()?.suspend();
        Some(Exclusion)
    })
}

pub(in crate::gpu) fn exclude_if_enabled() -> Option<Exclusion> {
    if super::history(super::group::LOWER) { exclude() } else { None }
}
