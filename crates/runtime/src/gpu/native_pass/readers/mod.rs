mod sites;
mod state;

pub(crate) use sites::{install_sites, plan_sites};
pub(super) use sites::{arm, end, stop, MAX_EPOCH};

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
            },
            Site {
                code: Fingerprint { rva: 0x911100, len: 6, hash: 0x82d75a35aabe38aa },
                abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
                handler: sites::Handler::Lifetime(encoder_generation),
            },
        ],
        callers: &[
            Fingerprint { rva: 0x910f60, len: 35, hash: 0x720e6447049ccb6d },
            Fingerprint { rva: 0x911100, len: 24, hash: 0x64094133d0d18a07 },
        ],
    }
}

mod types;
pub(super) use types::{Field, LowerLeaf, Value, WalkTitle};
use types::{Capture, FrozenMember, Group, GroupState};

macro_rules! reader_groups {
    ($($group:ident,)*) => {
        $(mod $group;)*

        #[derive(Clone, Default)]
        pub(super) struct GroupStates {
            $($group: Option<$group::State>,)*
        }

        $(impl GroupState for $group::State {
            fn get(states: &GroupStates) -> Option<&Self> { states.$group.as_ref() }
            fn get_mut(states: &mut GroupStates) -> &mut Self {
                states.$group.get_or_insert_with(Self::default)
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
    // pass,
    // blend,
    // raster_depth,
    // view_clear,
    // assembly,
    // indirect,
    // shader,
}

fn site_groups() -> impl Iterator<Item = Sites> {
    std::iter::once(lifetime_sites()).chain(GROUPS.iter().map(|group| (group.sites)()))
}

fn encoder_generation(args: &HookArgs<'_>) {
    let _ = state::begin_generation(args.gpr(7), args.epoch);
}

pub(super) type MemberState = Result<state::Snapshot<GroupStates>, TraceId>;

pub(super) struct WalkVersions {
    title: WalkTitle,
    pub(super) entry: MemberState,
    pub(super) members: Vec<(u16, MemberState)>,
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
        let _cost = super::cost::TickPair::start(super::cost::Group::ReaderEntrySnapshot);
        let entry = snapshot(epoch, title.encoder, title.cb, mapping, producer);
        Some(Self { title, entry, members: Vec::new() })
    }

    pub(super) fn issue(&mut self, epoch: u64, encoder: u64, cb: u64, mapping: u64, producer: u64, bit: u16) {
        let _cost = super::cost::TickPair::start(super::cost::Group::ReaderMemberVersion);
        let result = if !state::verify_cb(encoder, cb, mapping) {
            Err(unavailable(state::Loss::Encoder))
        } else {
            self.entry.as_ref().map_err(|trace| *trace).and_then(|entry| {
                let reaching = snapshot(epoch, encoder, cb, mapping, producer)?;
                if reaching.generation != entry.generation {
                    return Err(unavailable(state::Loss::Generation));
                }
                Ok(reaching)
            })
        };
        self.members.push((bit, result));
    }
}

fn snapshot(epoch: u64, encoder: u64, cb: u64, mapping: u64, producer: u64) -> MemberState {
    let result = if sites::registry().is_some_and(|registry| !registry.group_installed(LIFETIME_GROUP)) {
        Err(state::Loss::Generation)
    } else {
        state::snapshot(encoder, cb, mapping, producer, epoch)
    };
    result.map_err(unavailable)
}


pub(super) fn fields() -> impl Iterator<Item = &'static Field> {
    GROUPS.iter().flat_map(|group| group.fields)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Projection {
    pub(super) values: Vec<GameField<Value>>,
    pub(super) generation: Option<u64>,
    deferred: Option<Deferred>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Deferred {
    title: WalkTitle,
    bit: u16,
    state: state::Snapshot<GroupStates>,
    entry: state::Snapshot<GroupStates>,
    fields: Vec<usize>,
}

impl Projection {
    pub(super) fn resolve(&mut self, memory: &super::game::GameMemory<'_>) {
        let Some(deferred) = self.deferred.take() else { return };
        let _cost = super::cost::TickPair::start(super::cost::Group::ReaderSubmission);
        let member = FrozenMember {
            walk: deferred.title, bit: deferred.bit, state: &deferred.state, entry: &deferred.entry,
        };
        for (i, field) in fields().enumerate() {
            if deferred.fields.contains(&i) && let Some(resolve) = field.resolve {
                self.values[i] = resolve(&member, memory);
            }
        }
    }
}

pub(super) fn project(walk: &WalkVersions, bit: u16, member: Option<&MemberState>) -> Option<Projection> {
    if GROUPS.is_empty() {
        return None;
    }
    let _cost = super::cost::TickPair::start(super::cost::Group::ReaderProjection);
    let frozen = match (member, &walk.entry) {
        (Some(Ok(state)), Ok(entry)) => Ok(FrozenMember { walk: walk.title, bit, state, entry }),
        (Some(Err(trace)), _) | (_, Err(trace)) => Err(*trace),
        (None, _) => Err(TraceId { reason: "no_title_issue", next_rva: 0xad8f11 }),
    };
    let mut deferred = Vec::new();
    let mut values = Vec::new();
    for group in GROUPS {
        let installed = sites::registry().is_some_and(|registry| registry.group_installed(group.name));
        for field in group.fields {
            let value = match &frozen {
                _ if !installed => GameField::Unreadable(TraceId {
                    reason: "reader_group_refused", next_rva: field.next_rva,
                }),
                Ok(member) => {
                    let result = (group.project)(field, member);
                    if matches!(result, types::FieldState::AtSubmission) && field.resolve.is_some() {
                        deferred.push(values.len());
                    }
                    member.value(field, result)
                }
                Err(trace) => GameField::Unreadable(*trace),
            };
            values.push(value);
        }
    }
    let generation = frozen.as_ref().ok().map(|member| member.state.generation);
    let deferred = frozen.ok().filter(|_| !deferred.is_empty()).map(|member| Deferred {
        title: member.walk, bit: member.bit, state: member.state.clone(),
        entry: member.entry.clone(), fields: deferred,
    });
    Some(Projection { values, generation, deferred })
}
