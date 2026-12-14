mod order_sites;
mod submit_sites;
pub(crate) use order_sites::finish_acb_signal;
pub(in crate::gpu::native_pass) mod proof;
pub(super) mod pool;
mod projection;
pub(super) use projection::{Projection, projection_counts, prepare as prepare_projection};
pub(super) mod cull;
mod sites;
#[path = "../viewport_bind.rs"]
pub(super) mod viewport_bind;
pub(super) use projection::memory_usage as projection_memory;
pub(super) use shader::{PACKET_PAIR_LIMIT, PacketHeader, PacketHeaderError, packet_header, packet_header_snapshot};
pub(super) use pass::packet_color_formats;
pub(super) use state::memory_usage as state_memory;

fn install_reservation() {
    super::memory::reserve(true, || allocate_reservation(super::packet::install));
}

pub(in crate::gpu::native_pass) fn allocate_reservation(packet: impl FnOnce() -> usize) -> usize {
    state::install();
    projection::install();
    let (book, versions) = state::reservation_bytes();
    book + versions + projection::reservation_bytes() + packet()
}

pub(super) fn receipt_memory() -> (super::memory::Usage, super::memory::Usage, super::memory::Usage, super::memory::Usage) {
    let shader = shader::memory_usage();
    let blend = blend::memory_usage();
    let (views, targets) = pass::memory_usage();
    let (raster, depth) = raster_depth::memory_usage();
    let (publications, a10_ring) = indirect::memory_usage();
    let registered: super::memory::Usage = [shader, blend, targets, depth, publications].into_iter().sum();
    let register = super::memory::Usage::new(sites::registration_entries(), registered.bytes());
    let receipts = [views, raster, a10_ring, proof::memory_usage()].into_iter().sum();
    (register, publications, a10_ring, receipts)
}
mod state;

pub(crate) use sites::{install_sites, plan_sites, Plan};
pub(super) use sites::{arm, end, registry, stop, Registry, MAX_EPOCH, MAX_SITES, DEFAULT_OFF, CULL_ON_DISABLES, ORDER_ON_DISABLES, ORDER_ON_CULL_OFF};
pub(super) use sites::spot_setup_ready;
pub(super) use shader::spot_programs;
pub(super) use sites::{capture_registration, render_registration, render_registration_load};
pub(super) use state::Loss;
pub(super) use state::{book_counts, fixed_counts, prepare as prepare_book};
pub(super) use state::{Lifetime, submit_lifetime, retire};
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

mod slots;
pub(super) use slots::{take as take_root_record, RootRecord};
#[cfg(test)]
pub(super) use slots::SlotRef;
mod streams;
pub(super) use streams::{compacted_start, in_compacted, renderer_global as stream_renderer_global};
mod types;
pub(super) use streams::{render as render_streams, set_switch as set_stream_switch};
// The kept stream table and its refusals, read-only, for the CP side and the C2-W mapping.
#[allow(unused_imports)]
pub(super) use streams::{StreamTable, TableRefusal};
// The row draw's stream table, taken at the draw's guard, and its discard for a guard that ends without a receipt.
#[allow(unused_imports)]
pub(super) use streams::{discard_row_stream, take_row_stream};
pub(super) use indirect::{Comparison as A10Comparison, Failure as A10Failure, DrawRange, render as render_a10};
pub(super) use shader::{HEADER_PAIR_GROUPS, HEADER_PAIR_REGISTERS};
pub(super) use types::{Field, LowerLeaf, ProgramOrigin, ShaderStage, Source, Value, WalkTitle};
pub(super) use types::HeaderInput;

pub(super) fn capture_epoch() -> u64 {
    sites::epoch_relaxed()
}
use types::{Capture, Group, GroupState};
pub(super) use types::FrozenMember;
pub(super) use indirect::{COPY_CAPACITY as A10_COPY_CAPACITY, Publication as IndirectPublication};
#[cfg(test)]
pub(super) use indirect::RecordCopy as IndirectRecordCopy;
use projection::{IssueRows, IssueVersion, project};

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

        const FIELD_COUNT: usize = 0 $(+ $group::FIELDS.len())*;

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
    [lifetime_sites(), order_sites::sites()].into_iter().chain(GROUPS.iter().map(|group| (group.sites)()))
        .chain([order_sites::copy_sites(), cull::sites()]).chain(proof::site_groups())
}

fn optional_callers(rva: u64) -> &'static [Fingerprint] {
    match rva {
        0xa23f00 => indirect::diagnostic::CALLERS,
        streams::RETIRE_SITE => streams::RETIRE_CALLERS,
        streams::BIND_SITE => streams::BIND_CALLERS,
        _ => {
            let callers = order_sites::callers(rva);
            if callers.is_empty() { cull::callers(rva) } else { callers }
        }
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

pub(super) struct WalkVersions {
    epoch: u64,
    title: WalkTitle,
    shader_diagnostics: bool,
    polygon_mode: Option<u32>,
    pub(super) entry: MemberState,
    members: IssueRows,
    indirect: Option<DrawRange>,
}

use super::game::TraceId;

fn unavailable(reason: state::Loss) -> TraceId {
    TraceId { reason: reason.name(), next_rva: 0x910f7e }
}

impl WalkVersions {
    pub(super) fn enter(
        epoch: u64, title: WalkTitle, mapping: u64, producer: u64, memory: &super::game::GameMemory<'_>,
    ) -> Option<Self> {
        if sites::epoch() != epoch || epoch == 0 {
            return None;
        }
        let _cost = PhaseTimer::start(Phase::EntrySnapshot, epoch);
        let entry = snapshot(epoch, title.encoder, title.cb, mapping, producer, 0xad8bc0);
        Some(Self {
            epoch, title, entry, polygon_mode: super::game::read_shadow_polygon_mode(memory, title.context), members: IssueRows::default(), indirect: None, shader_diagnostics: !optional_site_disabled(0x1d10b90),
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
        if !self.members.push(IssueVersion { bit, state: result, modifier, indirect }) {
            metrics::note_loss(epoch, Loss::Full, 0xad8f11);
        }
    }

    /// The issue rows for the direct member input, in issue order. A row whose encoder or
    /// generation was not proved at issue has no receipt; an A10 refusal keeps its own trace.
    pub(super) fn issue_readings(&self) -> impl Iterator<Item = IssueReading> + '_ {
        self.members.iter().map(|row| IssueReading {
            bit: row.bit,
            receipt: row.state.as_ref().map(|snapshot| snapshot.sequence).map_err(|trace| *trace),
            draw: row.indirect.map(|copy| (copy.base, copy.words, copy.reaching())).map_err(|failure| failure.trace()),
        })
    }

    /// The issue rows for the direct run input, in issue order: the title's root call that reached
    /// each issue, the index the encoder held at it, and the kept stream table of that root call,
    /// looked up once a root call. A row with no proved snapshot carries its trace in every part.
    pub(super) fn issue_runs(&self) -> impl Iterator<Item = IssueRun> + '_ {
        let mut last: Option<(u64, Result<(VertexStream, u64), TraceId>)> = None;
        self.members.iter().map(move |row| {
            let (state, entry) = match (&row.state, &self.entry) {
                (Ok(state), Ok(entry)) => (state, entry),
                (Err(trace), _) | (_, Err(trace)) => return IssueRun::unread(row.bit, *trace),
            };
            let frozen = FrozenMember {
                walk: self.title, bit: row.bit, state, entry, shader_modifier: None, polygon_mode: self.polygon_mode,
                indirect: row.indirect, groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
            };
            let roots = frozen.group::<bindings::State>();
            let call = bindings::walk_call(roots, &frozen);
            let stream = match (&call, &last) {
                (Ok(call), Some((sequence, table))) if *sequence == call.sequence => *table,
                _ => {
                    let table = kept_stream(bindings::stream_table(roots, &frozen));
                    last = call.as_ref().ok().map(|call| (call.sequence, table));
                    table
                }
            };
            IssueRun {
                bit: row.bit,
                receipt: Ok(state.sequence),
                call,
                index: assembly::reaching_index(frozen.group::<assembly::State>()),
                stream,
            }
        })
    }

    /// The issue rows' root call records, in issue order: the ticket of the slot bytes and material
    /// kept at the title's root call that reached each issue, scoped to the same proved snapshot.
    pub(super) fn issue_records(&self) -> impl Iterator<Item = IssueRecord> + '_ {
        self.members.iter().map(move |row| {
            let (state, entry) = match (&row.state, &self.entry) {
                (Ok(state), Ok(entry)) => (state, entry),
                (Err(trace), _) | (_, Err(trace)) => return IssueRecord { bit: row.bit, receipt: Err(*trace), ticket: Err(*trace) },
            };
            let frozen = FrozenMember {
                walk: self.title, bit: row.bit, state, entry, shader_modifier: None, polygon_mode: self.polygon_mode,
                indirect: row.indirect, groups: ProjectedGroups::default(), inherited: ProjectedGroups::default(),
            };
            IssueRecord {
                bit: row.bit,
                receipt: Ok(state.sequence),
                ticket: bindings::walk_record(frozen.group::<bindings::State>(), &frozen),
            }
        })
    }

    pub(super) fn title(&self) -> WalkTitle { self.title }

    /// The walk's entry snapshot sequence, the receipt of the walk-level title values.
    pub(super) fn receipt(&self) -> Result<u64, TraceId> {
        self.entry.as_ref().map(|snapshot| snapshot.sequence).map_err(|trace| *trace)
    }

    pub(super) fn rows_dropped(&self) -> bool { self.members.dropped }
}

use crate::gpu::native_pass::direct::members::{kept_stream, IssueReading, IssueRecord, IssueRun};
use crate::gpu::native_pass::direct::record::VertexStream;

impl Drop for WalkVersions {
    fn drop(&mut self) {
        let _cost = PhaseTimer::start(Phase::Release, self.epoch);
        self.members.clear();
        let _ = std::mem::replace(&mut self.entry, Err(unavailable(Loss::Generation)));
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
