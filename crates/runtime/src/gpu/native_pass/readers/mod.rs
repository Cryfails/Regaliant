mod sites;
mod state;

pub(crate) use sites::{install_sites, plan_sites};
pub(super) use sites::{arm, end, stop, MAX_EPOCH};

use sites::{Abi, Fingerprint, HookArgs, Site, Sites};

#[derive(Clone, Default)]
struct GroupStates;

const LIFETIMES: Sites = Sites {
    name: "encoder_lifetime",
    hooks: &[
        Site {
            code: Fingerprint { rva: 0x910f7e, len: 5, hash: 0x28b9eeab7ef4fad8 },
            abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
            handler: encoder_generation,
        },
        Site {
            code: Fingerprint { rva: 0x911100, len: 6, hash: 0x82d75a35aabe38aa },
            abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
            handler: encoder_generation,
        },
    ],
    callers: &[
        Fingerprint { rva: 0x910f60, len: 35, hash: 0x720e6447049ccb6d },
        Fingerprint { rva: 0x911100, len: 24, hash: 0x64094133d0d18a07 },
    ],
};

fn site_groups() -> impl Iterator<Item = Sites> {
    std::iter::once(LIFETIMES)
}

fn encoder_generation(args: &HookArgs<'_>) {
    let _ = state::begin_generation(args.gpr(7), args.epoch);
}

pub(super) type MemberState = Result<state::Snapshot<GroupStates>, TraceId>;

pub(super) struct WalkVersions {
    pub(super) entry: MemberState,
    pub(super) members: Vec<(u16, MemberState)>,
}

use super::game::TraceId;

fn unavailable(reason: state::Loss) -> TraceId {
    TraceId { reason: reason.name(), next_rva: 0x910f7e }
}

impl WalkVersions {
    pub(super) fn enter(epoch: u64, encoder: u64, cb: u64, mapping: u64, producer: u64) -> Option<Self> {
        if sites::epoch() != epoch || epoch == 0 {
            return None;
        }
        let _cost = super::cost::TickPair::start(super::cost::Group::ReaderEntrySnapshot);
        let entry = snapshot(epoch, encoder, cb, mapping, producer);
        Some(Self { entry, members: Vec::new() })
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
    let result = if sites::registry().is_some_and(|registry| !registry.group_installed(LIFETIMES.name)) {
        Err(state::Loss::Generation)
    } else {
        state::snapshot(encoder, cb, mapping, producer, epoch)
    };
    result.map_err(unavailable)
}
