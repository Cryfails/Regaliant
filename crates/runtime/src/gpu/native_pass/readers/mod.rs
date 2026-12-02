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
