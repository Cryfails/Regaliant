mod pool;
mod sites;
mod state;

pub(crate) use sites::{install_sites, plan_sites};
pub(super) use sites::{arm, end, registry, stop, MAX_EPOCH, MAX_SITES, DEFAULT_OFF};
pub(super) use state::Loss;
pub(super) use state::{book_counts, fixed_counts, prepare as prepare_book};
pub(super) use state::{Lifetime, retire};
use super::cost::reader::{self as metrics, Phase, PhaseTimer};

use sites::{Abi, Fingerprint, HookArgs, Site, Sites};

const LIFETIME_GROUP: &str = "encoder_lifetime";

fn lifetime_sites() -> Sites {
    Sites {
        name: LIFETIME_GROUP,
        hooks: vec![
            Site {
                code: Fingerprint { rva: 0x910f7e, len: 5, hash: 0x28b9eeab7ef4fad8 },
                abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
                handler: sites::Handler::Lifetime(encoder_generation),
                optional: false,
            },
            Site {
                code: Fingerprint { rva: 0x911100, len: 6, hash: 0x82d75a35aabe38aa },
                abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
                handler: sites::Handler::Lifetime(encoder_generation),
                optional: false,
            },
        ],
        callers: &[
            Fingerprint { rva: 0x910f60, len: 35, hash: 0x720e6447049ccb6d },
            Fingerprint { rva: 0x911100, len: 24, hash: 0x64094133d0d18a07 },
        ],
    }
}

mod types;
pub(super) use indirect::{Comparison as A10Comparison, Failure as A10Failure, DrawRange, render as render_a10};
pub(super) use shader::{HEADER_PAIR_GROUPS, HEADER_PAIR_REGISTERS};
pub(super) use types::{Field, LowerLeaf, ProgramOrigin, ShaderStage, Source, Value, WalkTitle};

pub(super) fn capture_epoch() -> u64 {
    sites::epoch_relaxed()
}
use types::{Capture, FrozenMember, Group, GroupState};

macro_rules! reader_groups {
    ($($group:ident,)*) => {
        $(mod $group;)*

        fn install_groups() {
            $($group::install();)*
        }

        #[derive(Clone, Default)]
        pub(super) struct GroupStates {
            $($group: <$group::State as state::VersionFields>::Frozen,)*
        }

        #[derive(Default)]
        struct ProjectedGroups {
            $($group: std::cell::OnceCell<Option<$group::State>>,)*
        }

        fn install_versions() -> usize {
            0 $(+ <$group::State as state::VersionFields>::install_versions())*
        }

        $(impl GroupState for $group::State {
            fn versions_mut(states: &mut GroupStates) -> &mut Self::Frozen { &mut states.$group }
            fn project_state<'a>(states: &GroupStates, cache: &'a ProjectedGroups) -> Option<&'a Self> {
                cache.$group.get_or_init(|| <Self as state::VersionFields>::read(&states.$group)).as_ref()
            }
        })*

        static GROUPS: &[Group] = &[$(
            Group {
                name: stringify!($group),
                fields: $group::FIELDS,
                sites: || Sites {
                    name: stringify!($group),
                    callers: $group::CALLERS,
                    hooks: $group::SITES.iter().enumerate().map(|(index, site)| Site {
                        code: site.code,
                        abi: site.abi,
                        optional: sites::optional(site.code.rva),
                        handler: sites::Handler::Group {
                            index,
                            call: |index, args| $group::capture(
                                &$group::SITES[index], args, &Capture::<$group::State>::new(args.epoch),
                            ),
                        },
                    }).collect(),
                },
                project: |field, member| $group::project(field, member.group::<$group::State>(), member),
            },
        )*];
    };
}

reader_groups! {
    pass,
    blend,
    raster_depth,
    view_clear,
    assembly,
    indirect,
    shader,
    bindings,
}

fn site_groups() -> impl Iterator<Item = Sites> {
    std::iter::once(lifetime_sites()).chain(GROUPS.iter().map(|group| (group.sites)()))
}

fn optional_callers(rva: u64) -> &'static [Fingerprint] {
    match rva {
        0xa23f00 => indirect::diagnostic::CALLERS,
        _ => &[],
    }
}

fn optional_site_disabled(rva: u64) -> bool {
    sites::registry().is_none_or(|registry| !registry.optional_enabled(rva))
}

fn field_gate(field: &Field, group_error: Option<&'static str>, enabled: impl FnOnce(u64) -> bool) -> Option<TraceId> {
    group_error.or_else(|| {
        (field.name == "pipeline.topology" && !enabled(u64::from(field.next_rva)))
            .then_some("optional_site_disabled")
    }).map(|reason| TraceId { reason, next_rva: field.next_rva })
}

fn encoder_generation(args: &HookArgs<'_>) -> Result<(), state::Failure> {
    state::begin_generation(args.gpr(7), args.epoch)
}

pub(super) type MemberState = Result<state::Snapshot<GroupStates>, TraceId>;

struct IssueVersion {
    bit: u16,
    state: MemberState,
    modifier: Option<u64>,
    indirect: Result<indirect::RecordCopy, A10Failure>,
}

pub(super) struct WalkVersions {
    epoch: u64,
    title: WalkTitle,
    shader_diagnostics: bool,
    pub(super) entry: MemberState,
    members: Vec<IssueVersion>,
    indirect: Option<DrawRange>,
}

use super::game::{GameField, TraceId};

fn unavailable(reason: state::Loss) -> TraceId {
    TraceId { reason: reason.name(), next_rva: 0x910f7e }
}

impl WalkVersions {
    pub(super) fn enter(epoch: u64, title: WalkTitle, mapping: u64, producer: u64) -> Option<Self> {
        if sites::epoch() != epoch || epoch == 0 {
            return None;
        }
        let _cost = PhaseTimer::start(Phase::EntrySnapshot, epoch);
        let entry = snapshot(epoch, title.encoder, title.cb, mapping, producer, 0xad8bc0);
        Some(Self {
            epoch, title, entry, members: Vec::new(), indirect: None, shader_diagnostics: !optional_site_disabled(0x1d10b90),
        })
    }

    pub(super) fn project_members(walk: Option<&Self>) -> impl FnMut(u16) -> Option<Projection> + '_ {
        let mut versions = walk.map(|walk| walk.members.iter()).into_iter().flatten().peekable();
        move |bit| {
            let walk = walk?;
            let _cost = PhaseTimer::start(Phase::Projection, walk.epoch);
            while versions.peek().is_some_and(|row| row.bit < bit) {
                versions.next();
            }
            let matching = versions.next_if(|row| row.bit == bit);
            project(walk, bit, matching)
        }
    }

    pub(super) fn lifetime(&self) -> Option<Lifetime> {
        self.entry.as_ref().ok().map(|entry| Lifetime::new(self.epoch, self.title.encoder, self.title.cb, entry.generation))
    }

    pub(super) fn indirect_range(&mut self, draw: DrawRange) {
        self.indirect = Some(draw);
    }

    pub(super) fn issue(&mut self, epoch: u64, encoder: u64, cb: u64, mapping: u64, producer: u64, bit: u16) {
        let _cost = PhaseTimer::start(Phase::MemberVersion, epoch);
        let result = if !state::verify_cb(encoder, cb, mapping) {
            metrics::note_loss(epoch, Loss::Encoder, 0xad8f11);
            Err(unavailable(state::Loss::Encoder))
        } else {
            self.entry.as_ref().map_err(|trace| *trace).and_then(|entry| {
                let reaching = snapshot(epoch, encoder, cb, mapping, producer, 0xad8f11)?;
                if reaching.generation != entry.generation {
                    metrics::note_loss(epoch, Loss::Generation, 0xad8f11);
                    return Err(unavailable(state::Loss::Generation));
                }
                Ok(reaching)
            })
        };
        let modifier = self.shader_diagnostics.then(|| shader::take_modifier(epoch, cb, mapping)).flatten();
        let indirect = indirect::freeze(epoch, self.indirect, bit);
        self.members.push(IssueVersion { bit, state: result, modifier, indirect });
    }
}

fn snapshot(epoch: u64, encoder: u64, cb: u64, mapping: u64, producer: u64, site: u64) -> MemberState {
    let result = if sites::registry().is_none_or(|registry| {
        !registry.group_installed(LIFETIME_GROUP) || !registry.group_enabled(LIFETIME_GROUP)
    }) {
        Err(state::Loss::Generation.into())
    } else {
        state::snapshot(encoder, cb, mapping, producer, epoch)
    };
    result.map_err(|failure| {
        if failure.first {
            metrics::note_loss(epoch, failure.why, site);
        }
        unavailable(failure.why)
    })
}


pub(super) fn all_groups_registered() -> bool {
    GROUPS.len() == 8
}

pub(super) fn fields() -> impl Iterator<Item = &'static Field> {
    GROUPS.iter().flat_map(|group| group.fields)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Projection {
    pub(super) values: Vec<GameField<Value>>,
    pub(super) generation: Option<u64>,
    pub(super) indirect: Option<indirect::RecordCopy>,
    deferred: Option<Deferred>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Deferred {
    epoch: u64,
    title: WalkTitle,
    bit: u16,
    state: state::Snapshot<GroupStates>,
    entry: state::Snapshot<GroupStates>,
    fields: Vec<usize>,
}

impl Projection {
    pub(super) fn resolve(&mut self, memory: &super::game::GameMemory<'_>) {
        let Some(epoch) = self.deferred.as_ref().map(|deferred| deferred.epoch) else { return };
        let _cost = PhaseTimer::start(Phase::Submission, epoch);
        let deferred = self.deferred.take().unwrap();
        let member = FrozenMember {
            walk: deferred.title, bit: deferred.bit, state: &deferred.state, entry: &deferred.entry, shader_modifier: None,
            indirect: Err(A10Failure::NoRange), groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
        };
        for (i, field) in fields().enumerate() {
            if deferred.fields.contains(&i) && let Some(resolve) = field.resolve {
                self.values[i] = resolve(&member, memory);
            }
        }
    }
}

fn project(walk: &WalkVersions, bit: u16, member: Option<&IssueVersion>) -> Option<Projection> {
    if GROUPS.is_empty() {
        return None;
    }
    let frozen = match (member, &walk.entry) {
        (Some(issue), Ok(entry)) => issue.state.as_ref().map(|state| FrozenMember {
            walk: walk.title, bit, state, entry, shader_modifier: issue.modifier, indirect: issue.indirect,
            groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
        }).map_err(|trace| *trace),
        (_, Err(trace)) => Err(*trace),
        (None, _) => Err(TraceId { reason: "no_title_issue", next_rva: 0xad8f11 }),
    };
    let mut deferred = Vec::new();
    let mut values = Vec::new();
    let mut indirect = None;
    for group in GROUPS {
        let group_error = match sites::registry() {
            Some(registry) if registry.group_installed(group.name) => {
                (!registry.group_enabled(group.name)).then_some("required_site_disabled")
            }
            _ => Some("reader_group_refused"),
        };
        for field in group.fields {
            let error = field_gate(field, group_error, |rva| !optional_site_disabled(rva));
            let value = match (error, &frozen) {
                (Some(trace), _) => GameField::Unreadable(trace),
                (_, Ok(member)) => {
                    let result = (group.project)(field, member);
                    if matches!(field.lower, LowerLeaf::RawArgument(_)) && matches!(result, types::FieldState::Read(_)) {
                        indirect = member.indirect.ok();
                    }
                    if matches!(result, types::FieldState::AtSubmission) && field.resolve.is_some() {
                        deferred.push(values.len());
                    }
                    member.value(field, result)
                }
                (_, Err(trace)) => GameField::Unreadable(*trace),
            };
            values.push(value);
        }
    }
    let generation = frozen.as_ref().ok().map(|member| member.state.generation);
    let deferred = frozen.ok().filter(|_| !deferred.is_empty()).map(|member| Deferred {
        epoch: walk.epoch, title: member.walk, bit: member.bit, state: member.state.clone(),
        entry: member.entry.clone(), fields: deferred,
    });
    Some(Projection { values, generation, indirect, deferred })
}


impl super::predict::SubmissionInput for Option<Projection> {
    fn reads_indirect(&self) -> bool {
        self.is_some()
    }

    fn resolve(&mut self, memory: &super::game::GameMemory<'_>) {
        if let Some(projection) = self {
            projection.resolve(memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_optional_topology_site_leaves_index_fields_and_other_groups_enabled() {
        let topology = assembly::FIELDS.iter().find(|field| field.name == "pipeline.topology").unwrap();
        let disabled = |rva| rva != 0xab629c;
        assert_eq!(field_gate(topology, None, disabled).unwrap().reason, "optional_site_disabled");
        assert_eq!(field_gate(topology, None, |_| true), None);
        for field in fields().filter(|field| field.name != topology.name) {
            assert_eq!(field_gate(field, None, disabled), None);
        }
        let count = assembly::FIELDS.iter().find(|field| field.name == "index.count").unwrap();
        assert_eq!(field_gate(count, Some("required_site_disabled"), disabled).unwrap().reason, "required_site_disabled");
    }
}
