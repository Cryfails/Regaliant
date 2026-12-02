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

pub(super) fn project(walk: &WalkVersions, bit: u16, member: Option<&MemberState>) -> Vec<GameField<Value>> {
    if GROUPS.is_empty() {
        return Vec::new();
    }
    let _cost = super::cost::TickPair::start(super::cost::Group::ReaderProjection);
    let frozen = match (member, &walk.entry) {
        (Some(Ok(state)), Ok(entry)) => Ok(FrozenMember { walk: walk.title, bit, state, entry }),
        (Some(Err(trace)), _) | (_, Err(trace)) => Err(*trace),
        (None, _) => Err(TraceId { reason: "no_title_issue", next_rva: 0xad8f11 }),
    };
    GROUPS.iter().flat_map(|group| group.fields.iter().map(|field| {
        let failed = sites::registry().is_none_or(|registry| !registry.group_installed(group.name));
        if failed {
            return GameField::Unreadable(TraceId { reason: "reader_group_refused", next_rva: field.next_rva });
        }
        match &frozen {
            Ok(member) => member.value(field, (group.project)(field, member)),
            Err(trace) => GameField::Unreadable(*trace),
        }
    })).collect()
}
