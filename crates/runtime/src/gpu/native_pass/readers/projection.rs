use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::super::game::{GameField, GameMemory, TraceId};
use super::pool::{Handle, Pool};
use super::types::{FieldState, FrozenMember};
use super::{A10Failure, FIELD_COUNT, Field, GROUPS, GroupStates, LowerLeaf, MemberState, Phase, PhaseTimer,
    ProjectedGroups, Value, WalkTitle, WalkVersions, field_gate, indirect, optional_site_disabled, sites, state};

// At 1-1, round 9 projected 15,609 members at 1-in-8 sampling. Completed
// projections can live until report, so allow the rounded-up full-rate
// count. Issue rows live only until their walk closes.
const MEMBERS: usize = (15_609usize * 8).next_power_of_two();
const ISSUE_ROWS: usize = 8;
const ISSUE_CAPACITY: usize = super::super::witness::MAX_MEMBERS as usize;
const STRUCTURED: usize = MEMBERS * 12;
static OUTPUTS: OnceLock<Pool<ProjectedValues>> = OnceLock::new();
static LARGE_VALUES: OnceLock<Pool<Value>> = OnceLock::new();
static ISSUES: OnceLock<Pool<IssueBlock>> = OnceLock::new();
static DEFERRED: OnceLock<Pool<Deferred>> = OnceLock::new();
static DEFERRED_LIVE: AtomicUsize = AtomicUsize::new(0);
static DEFERRED_PEAK: AtomicUsize = AtomicUsize::new(0);
static OUTPUT_LIVE: AtomicUsize = AtomicUsize::new(0);
static OUTPUT_PEAK: AtomicUsize = AtomicUsize::new(0);
static LARGE_LIVE: AtomicUsize = AtomicUsize::new(0);
static LARGE_PEAK: AtomicUsize = AtomicUsize::new(0);
static ISSUE_LIVE: AtomicUsize = AtomicUsize::new(0);
static ISSUE_PEAK: AtomicUsize = AtomicUsize::new(0);
static OUTPUT_DROPS: AtomicU64 = AtomicU64::new(0);
static ISSUE_DROPS: AtomicU64 = AtomicU64::new(0);

pub(super) fn install() {
    OUTPUTS.get_or_init(|| Pool::new(MEMBERS, &OUTPUT_LIVE, &OUTPUT_PEAK));
    LARGE_VALUES.get_or_init(|| Pool::new(STRUCTURED, &LARGE_LIVE, &LARGE_PEAK));
    ISSUES.get_or_init(|| Pool::new(ISSUE_CAPACITY / ISSUE_ROWS, &ISSUE_LIVE, &ISSUE_PEAK));
    if super::fields().any(|field| field.resolve.is_some()) {
        DEFERRED.get_or_init(|| Pool::new(MEMBERS, &DEFERRED_LIVE, &DEFERRED_PEAK));
    }
}

pub(super) fn reservation_bytes() -> usize {
    OUTPUTS.get().map_or(0, Pool::bytes) + LARGE_VALUES.get().map_or(0, Pool::bytes)
        + ISSUES.get().map_or(0, Pool::bytes) + DEFERRED.get().map_or(0, Pool::bytes)
}

pub(in crate::gpu::native_pass) fn memory_usage() -> (super::super::memory::Usage, usize, usize) {
    let entries = [&OUTPUT_LIVE, &LARGE_LIVE, &ISSUE_LIVE, &DEFERRED_LIVE]
        .into_iter().map(|live| live.load(Relaxed)).sum();
    (super::super::memory::Usage::new(entries, reservation_bytes()),
        OUTPUT_PEAK.load(Relaxed), ISSUE_PEAK.load(Relaxed))
}

pub(in crate::gpu::native_pass) fn prepare() {
    for (live, peak) in [(&OUTPUT_LIVE, &OUTPUT_PEAK), (&LARGE_LIVE, &LARGE_PEAK), (&ISSUE_LIVE, &ISSUE_PEAK)] {
        peak.store(live.load(Relaxed), Relaxed);
    }
    OUTPUT_DROPS.store(0, Relaxed);
    ISSUE_DROPS.store(0, Relaxed);
}

pub(in crate::gpu::native_pass) fn projection_counts() -> [u64; 7] {
    [
        MEMBERS as u64, OUTPUT_PEAK.load(Relaxed) as u64, OUTPUT_DROPS.load(Relaxed),
        STRUCTURED as u64, LARGE_PEAK.load(Relaxed) as u64,
        ISSUE_PEAK.load(Relaxed) as u64 * ISSUE_ROWS as u64, ISSUE_DROPS.load(Relaxed),
    ]
}

fn output_dropped(epoch: u64) {
    OUTPUT_DROPS.fetch_add(1, Relaxed);
    super::metrics::note_loss(epoch, super::Loss::Full, 0xad8bc0);
}

pub(super) struct IssueVersion {
    pub(super) bit: u16,
    pub(super) state: MemberState,
    pub(super) modifier: Option<u64>,
    pub(super) indirect: Result<indirect::RecordCopy, A10Failure>,
}

struct IssueBlock {
    rows: [Option<IssueVersion>; ISSUE_ROWS],
    next: Option<Handle<IssueBlock>>,
}

#[derive(Default)]
pub(super) struct IssueRows {
    first: Option<Handle<IssueBlock>>,
    tail: Option<NonNull<IssueBlock>>,
    len: usize,
    pub(super) dropped: bool,
}

// The tail points into the chain exclusively owned by this value. Moving
// the list between producers does not move a cell in the fixed pool.
unsafe impl Send for IssueRows {}

impl IssueRows {
    pub(super) fn push(&mut self, issue: IssueVersion) -> bool {
        let offset = self.len % ISSUE_ROWS;
        if offset == 0 {
            let new = ISSUES.get().unwrap().reserve(IssueBlock { rows: [const { None }; ISSUE_ROWS], next: None });
            let Some(mut next) = new else {
                self.dropped = true;
                ISSUE_DROPS.fetch_add(1, Relaxed);
                return false;
            };
            let tail = NonNull::new(next.unique_ptr().unwrap());
            if let Some(mut prior) = self.tail {
                // The list owns every block, and push borrows the list exclusively.
                unsafe { prior.as_mut() }.next = Some(next);
            } else {
                self.first = Some(next);
            }
            self.tail = tail;
        }
        // The new or previous tail is in this list and has one owner.
        unsafe { self.tail.unwrap().as_mut() }.rows[offset] = Some(issue);
        self.len += 1;
        true
    }

    pub(super) fn clear(&mut self) {
        self.tail = None;
        // Unlink before recycling so a long walk cannot recurse while dropping.
        while let Some(mut block) = self.first.take() {
            self.first = block.get_mut().unwrap().next.take();
        }
        self.len = 0;
        self.dropped = false;
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = &IssueVersion> {
        let mut block = self.first.as_deref();
        (0..self.len).map(move |index| {
            let current = block.unwrap();
            let offset = index % ISSUE_ROWS;
            if offset + 1 == ISSUE_ROWS {
                block = current.next.as_deref();
            }
            current.rows[offset].as_ref().unwrap()
        })
    }
}

impl Drop for IssueRows {
    fn drop(&mut self) { self.clear(); }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    Bool, U32, U64, I32, Address, FloatBits, Format, Extent,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum StoredField {
    Unreadable { reason: &'static str, next_rva: u32 },
    Small(Scalar, u64),
    Large(Handle<Value>),
    Deferred(u32),
}

impl StoredField {
    fn store(field: GameField<Value>) -> Option<Self> {
        let (kind, word) = match field {
            GameField::Unreadable(trace) => return Some(Self::Unreadable { reason: trace.reason, next_rva: trace.next_rva }),
            GameField::Read(Value::Bool(v)) => (Scalar::Bool, u64::from(v)),
            GameField::Read(Value::U32(v)) => (Scalar::U32, u64::from(v)),
            GameField::Read(Value::U64(v)) => (Scalar::U64, v),
            GameField::Read(Value::I32(v)) => (Scalar::I32, u64::from(v as u32)),
            GameField::Read(Value::Address(v)) => (Scalar::Address, v),
            GameField::Read(Value::FloatBits(v)) => (Scalar::FloatBits, u64::from(v)),
            GameField::Read(Value::Format(v)) => (Scalar::Format, v.map_or(u64::MAX, |v| u64::from(v as u32))),
            GameField::Read(Value::Extent(w, h)) => (Scalar::Extent, (u64::from(w) << 32) | u64::from(h)),
            GameField::Read(value) => return LARGE_VALUES.get()?.reserve(value).map(Self::Large),
        };
        Some(Self::Small(kind, word))
    }

    fn value(&self) -> GameField<Value> {
        let (kind, word) = match self {
            Self::Unreadable { reason, next_rva } => return GameField::Unreadable(TraceId { reason, next_rva: *next_rva }),
            Self::Large(value) => return GameField::Read(**value),
            Self::Deferred(next_rva) => return GameField::Unreadable(TraceId {
                reason: "reaching_submission_version", next_rva: *next_rva,
            }),
            Self::Small(kind, word) => (*kind, *word),
        };
        GameField::Read(match kind {
            Scalar::Bool => Value::Bool(word != 0),
            Scalar::U32 => Value::U32(word as u32),
            Scalar::U64 => Value::U64(word),
            Scalar::I32 => Value::I32(word as i32),
            Scalar::Address => Value::Address(word),
            Scalar::FloatBits => Value::FloatBits(word as u32),
            Scalar::Format => Value::Format((word != u64::MAX).then_some(word as i32)),
            Scalar::Extent => Value::Extent((word >> 32) as u32, word as u32),
        })
    }
}

type ProjectedValues = [StoredField; FIELD_COUNT];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gates {
    refused: u8,
    disabled: u8,
    topology: bool,
}

impl Gates {
    fn capture() -> Self {
        let mut gates = Self { refused: 0, disabled: 0, topology: !optional_site_disabled(0xab629c) };
        for (i, group) in GROUPS.iter().enumerate() {
            match sites::registry() {
                Some(registry) if registry.group_installed(group.name) => {
                    if !registry.group_enabled(group.name) { gates.disabled |= 1 << i; }
                }
                _ => gates.refused |= 1 << i,
            }
        }
        gates
    }

    fn error(self, group: usize, field: &Field) -> Option<TraceId> {
        let error = if self.refused & (1 << group) != 0 {
            Some("reader_group_refused")
        } else if self.disabled & (1 << group) != 0 {
            Some("required_site_disabled")
        } else {
            None
        };
        field_gate(field, error, |_| self.topology)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Values {
    Uniform { trace: TraceId, gates: Gates },
    Fields(Handle<ProjectedValues>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Projection {
    values: Values,
    pub(in crate::gpu::native_pass) generation: Option<u64>,
    pub(in crate::gpu::native_pass) indirect: Option<indirect::RecordCopy>,
    deferred: Option<Handle<Deferred>>,
    pub(super) cull_seal: Option<super::cull::PublicationSeal>,
    pub(super) indirect_failure: Option<A10Failure>,
    cull_epoch: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Deferred {
    epoch: u64,
    title: WalkTitle,
    bit: u16,
    state: state::Snapshot<GroupStates>,
    entry: state::Snapshot<GroupStates>,
    polygon_mode: Option<u32>,
}

impl Projection {
    pub(in crate::gpu::native_pass) fn value(&self, index: usize, field: &Field) -> GameField<Value> {
        match &self.values {
            Values::Fields(fields) => fields[index].value(),
            Values::Uniform { trace, gates } => {
                let mut end = 0;
                let index = GROUPS.iter().position(|group| {
                    end += group.fields.len();
                    index < end
                }).unwrap();
                GameField::Unreadable(gates.error(index, field).unwrap_or(*trace))
            }
        }
    }

    fn resolve(&mut self, memory: &GameMemory<'_>) -> bool {
        self.cull_epoch = super::cull::capture_epoch();
        if self.cull_epoch != 0 {
            self.cull_seal = self.indirect.map(|copy| super::cull::seal_publication(self.cull_epoch, copy));
        }
        let Some(epoch) = self.deferred.as_ref().map(|deferred| deferred.epoch) else { return true };
        let _cost = PhaseTimer::start(Phase::Submission, epoch);
        let deferred = self.deferred.take().unwrap();
        let member = FrozenMember {
            walk: deferred.title, bit: deferred.bit, state: &deferred.state, entry: &deferred.entry, shader_modifier: None, polygon_mode: deferred.polygon_mode,
            indirect: Err(A10Failure::NoRange), groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
        };
        let Values::Fields(fields) = &mut self.values else { return true };
        if fields.get_mut().is_none() {
            let Some(copy) = OUTPUTS.get().unwrap().reserve_with(|| Some((**fields).clone())) else {
                output_dropped(deferred.epoch);
                return false;
            };
            *fields = copy;
        }
        let fields = fields.get_mut().unwrap();
        for (field, stored) in super::fields().zip(fields) {
            if matches!(stored, StoredField::Deferred(_)) && let Some(resolve) = field.resolve {
                let Some(value) = StoredField::store(resolve(&member, memory)) else {
                    output_dropped(deferred.epoch);
                    return false;
                };
                *stored = value;
            }
        }
        true
    }
}

fn observe_fields(
    frozen: &FrozenMember<'_>, gates: Gates, mut write: impl FnMut(&Field, GameField<Value>, bool) -> Option<()>,
) -> Option<Option<indirect::RecordCopy>> {
    let mut indirect = None;
    for (i, group) in GROUPS.iter().enumerate() {
        for field in group.fields {
            if let Some(trace) = gates.error(i, field) {
                write(field, GameField::Unreadable(trace), false)?;
                continue;
            }
            let result = (group.project)(field, frozen);
            if matches!(field.lower, LowerLeaf::RawArgument(_)) && matches!(result, FieldState::Read(_)) {
                indirect = frozen.indirect.ok();
            }
            let deferred = matches!(result, FieldState::AtSubmission) && field.resolve.is_some();
            write(field, frozen.value(field, result), deferred)?;
        }
    }
    Some(indirect)
}

pub(super) fn project(walk: &WalkVersions, bit: u16, member: Option<&IssueVersion>) -> Option<Projection> {
    let gates = Gates::capture();
    project_with_gates(walk, bit, member, gates)
}

fn project_with_gates(walk: &WalkVersions, bit: u16, member: Option<&IssueVersion>, gates: Gates) -> Option<Projection> {
    let frozen = match (member, &walk.entry) {
        (Some(issue), Ok(entry)) => issue.state.as_ref().map(|state| FrozenMember {
            walk: walk.title, bit, state, entry, shader_modifier: issue.modifier, polygon_mode: walk.polygon_mode, indirect: issue.indirect,
            groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
        }).map_err(|trace| *trace),
        (_, Err(trace)) => Err(*trace),
        (None, _) if walk.members.dropped => Err(TraceId { reason: "reader_capacity", next_rva: 0xad8f11 }),
        (None, _) => Err(TraceId { reason: "no_title_issue", next_rva: 0xad8f11 }),
    };
    let frozen = match frozen {
        Ok(member) => member,
        Err(trace) => return Some(Projection { values: Values::Uniform { trace, gates }, generation: None, indirect: None, deferred: None, cull_seal: None, indirect_failure: None, cull_epoch: 0 }),
    };
    let mut deferred = false;
    let mut indirect = None;
    let values = OUTPUTS.get().unwrap().reserve_with(|| {
        let mut values = [const { StoredField::Deferred(0) }; FIELD_COUNT];
        let mut rows = values.iter_mut();
        indirect = observe_fields(&frozen, gates, |field, value, resolve| {
            *rows.next().unwrap() = if resolve {
                deferred = true;
                StoredField::Deferred(field.next_rva)
            } else {
                StoredField::store(value)?
            };
            Some(())
        })?;
        Some(values)
    });
    let Some(values) = values else {
        output_dropped(walk.epoch);
        return None;
    };
    let deferred = if deferred {
        let value = DEFERRED.get().unwrap().reserve_with(|| Some(Deferred {
            epoch: walk.epoch, title: frozen.walk, bit: frozen.bit, state: frozen.state.clone(), entry: frozen.entry.clone(), polygon_mode: frozen.polygon_mode,
        }));
        if value.is_none() {
            output_dropped(walk.epoch);
            return None;
        }
        value
    } else {
        None
    };
    Some(Projection { values: Values::Fields(values), generation: Some(frozen.state.generation), indirect, deferred, cull_seal: None, indirect_failure: frozen.indirect.err(), cull_epoch: 0 })
}

impl super::super::predict::SubmissionInput for Option<Projection> {
    fn reads_indirect(&self) -> bool {
        // The settle comparison has no accepted coverage yet at this edge.
        // Keep the existing submit snapshot available during cull validation.
        self.as_ref().is_some_and(|projection| projection.cull_epoch == 0)
    }

    fn resolve(&mut self, memory: &GameMemory<'_>) {
        if self.as_mut().is_some_and(|projection| !projection.resolve(memory)) {
            *self = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};

    const TRACE: TraceId = TraceId { reason: "missed_observation", next_rva: 0x910f7e };
    const RUNS: u32 = 4_096;

    fn walk(entry: MemberState) -> WalkVersions {
        WalkVersions {
            epoch: 1, title: WalkTitle { section: 0, descriptor: 0, context: 0, encoder: 0, cb: 0 },
            shader_diagnostics: false, polygon_mode: None, entry, members: IssueRows::default(), indirect: None,
        }
    }

    fn issue(bit: u16, state: MemberState) -> IssueVersion {
        IssueVersion { bit, state, modifier: None, indirect: Err(A10Failure::NoRange) }
    }

    // The round 9 field loop used two unreserved Vecs and always emitted every field.
    fn round9(frozen: Result<&FrozenMember<'_>, TraceId>, gates: Gates) -> Vec<GameField<Value>> {
        let mut values = Vec::new();
        let mut deferred = Vec::new();
        match frozen {
            Ok(frozen) => {
                observe_fields(frozen, gates, |_, value, resolve| {
                    if resolve { deferred.push(values.len()); }
                    values.push(value);
                    Some(())
                }).unwrap();
            }
            Err(trace) => {
                for (i, group) in GROUPS.iter().enumerate() {
                    for field in group.fields {
                        values.push(GameField::Unreadable(gates.error(i, field).unwrap_or(trace)));
                    }
                }
            }
        }
        black_box(deferred);
        values
    }

    fn measure(do_one: impl Fn()) -> (f64, usize) {
        let start = Instant::now();
        let (_, allocations) = crate::allocation_test::count(|| {
            for _ in 0..RUNS {
                do_one();
            }
        });
        (start.elapsed().as_nanos() as f64 / f64::from(RUNS), allocations)
    }

    #[test]
    fn projection_matches_round9_and_allocates_nothing_after_install() {
        // The stream selection field answers by the stream switch, a static the tests of the streams, bindings and
        // proof groups turn on and off under this lock; without it the projection and the round 9 loop can read
        // different answers for the same field.
        let _serial = super::super::streams::serial();
        super::super::state::install();
        install();
        let gates = Gates { refused: 0b10, disabled: 0b100, topology: false };
        let old = round9(Err(TRACE), gates);
        let missing = walk(Err(TRACE));
        let filled = walk(Ok(state::Snapshot::fixture()));
        let reached = issue(7, filled.entry.clone());
        let entry = filled.entry.as_ref().unwrap();
        let frozen = FrozenMember {
            walk: filled.title, bit: 7, state: reached.state.as_ref().unwrap(), entry,
            shader_modifier: None, polygon_mode: filled.polygon_mode, indirect: reached.indirect,
            groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
        };
        let old_filled = round9(Ok(&frozen), gates);
        let projection = project_with_gates(&missing, 7, None, gates).unwrap();
        let filled_projection = project_with_gates(&filled, 7, Some(&reached), gates).unwrap();
        for (i, field) in super::super::fields().enumerate() {
            assert_eq!(projection.value(i, field), old[i]);
            assert_eq!(filled_projection.value(i, field), old_filled[i]);
        }
        let old = measure(|| { black_box(round9(Err(black_box(TRACE)), gates)); });
        let new = measure(|| { black_box(project_with_gates(black_box(&missing), 7, None, gates)); });
        let old_filled = measure(|| { black_box(round9(Ok(black_box(&frozen)), gates)); });
        let new_filled = measure(|| {
            black_box(project_with_gates(black_box(&filled), 7, Some(&reached), gates));
        });
        let old_issue = measure(|| {
            let mut rows = Vec::new();
            for bit in 0..25 { rows.push(issue(bit, Err(TRACE))); }
            assert!(black_box(rows.iter()).enumerate().all(|(i, issue)| i == usize::from(issue.bit)));
        });
        let new_issue = measure(|| {
            let mut rows = IssueRows::default();
            for bit in 0..25 { assert!(rows.push(issue(bit, Err(TRACE)))); }
            assert!(black_box(rows.iter()).enumerate().all(|(i, issue)| i == usize::from(issue.bit)));
        });
        let large = Value::Formats([None, Some(1), None, Some(3), None, Some(5), None, Some(7)]);
        assert_eq!(StoredField::store(GameField::Read(large)).unwrap().value(), GameField::Read(large));
        assert!(old.1 > 0 && old_filled.1 > 0);
        assert_eq!((new.1, new_filled.1, new_issue.1), (0, 0, 0));
        let (book, field) = state::reservation_bytes();
        println!("projection bench ns/member missing={:.1}->{:.1} readable={:.1}->{:.1} allocations={}->{} / {}->{} reserved_bytes book={book} fields={field} projection={}",
            old.0, new.0, old_filled.0, new_filled.0, old.1, new.1, old_filled.1, new_filled.1, reservation_bytes());
        println!("issue bench ns/member append+visit+drop={:.1}->{:.1} allocations={}->{}",
            old_issue.0 / 25.0, new_issue.0 / 25.0, old_issue.1, new_issue.1);
    }
}
