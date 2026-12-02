//! Title attachment requests, frozen with the shared encoder versions.

use super::super::game::TraceId;
use super::sites::{Abi, Fingerprint, HookArgs};
use super::state::Loss;
use super::types::{Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value};

const BIND: u32 = 0x912080;
const DISPATCH: u32 = 0xab6080;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    address: u64,
    // Format, type, usage, AA and view flags, in title order.
    bytes: Option<[u8; 5]>,
}

impl Owner {
    fn read(address: u64, read: &impl Fn(u64) -> Option<[u8; 5]>) -> Self {
        let bytes = address.checked_add(0x60).filter(|_| address != 0).and_then(read);
        Self { address, bytes }
    }

    fn accepted_color(self) -> Result<bool, TraceId> {
        if self.address == 0 {
            return Ok(false);
        }
        // The setter selects a color owner only for usage 1 or 3.
        self.bytes.map(|bytes| bytes[2] | 2 == 3).ok_or(OWNER_UNREADABLE)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Binding {
    colors: [Owner; 8],
    depth: Owner,
    flags: u32,
    extent: FieldState<(u32, u32)>,
}

impl Binding {
    fn read(
        set: &[u8; 80], read_owner: impl Fn(u64) -> Option<[u8; 5]>,
        read_extent: impl Fn(u64) -> Option<[u8; 8]>,
    ) -> Self {
        let depth = Owner::read(qword(set, 0x40), &read_owner);
        let colors: [Owner; 8] = std::array::from_fn(|i| {
            let address = qword(set, 8 * i);
            // The same owner may be configured in more than one slot.
            if address == depth.address {
                depth
            } else {
                Owner::read(address, &read_owner)
            }
        });
        let extent = (|| {
            // The setter takes its dimensions from the first usable color,
            // then from depth. The requested viewport is not rendering area.
            let mut target = depth;
            for owner in colors {
                if owner.accepted_color()? {
                    target = owner;
                    break;
                }
            }
            let bytes = target.address.checked_add(0x264)
                .filter(|_| target.address != 0).and_then(read_extent)
                .ok_or(trace("attachment_extent_source", BIND))?;
            Ok((word(&bytes, 0), word(&bytes, 4)))
        })();
        Self { colors, depth, flags: word(set, 0x48), extent: outcome(extent) }
    }

    fn owner(&self, slot: Option<u8>) -> Owner {
        match slot {
            Some(slot) => self.colors[slot as usize],
            None => self.depth,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pass {
    context: u64,
    list_owner: u64,
    index: u32,
    descriptor: Option<u64>,
}

impl Pass {
    fn new(context: u64, list_owner: u64, index: u32, descriptors: Option<u64>) -> Self {
        let descriptor = descriptors.filter(|&base| base != 0)
            .and_then(|base| base.checked_add(0x2cd30 + 0x28 * u64::from(index)));
        Self { context, list_owner, index, descriptor }
    }

    fn reaches(self, context: u64, descriptor: u64) -> Result<(), TraceId> {
        match self.descriptor {
            None => Err(trace("pass_descriptor_unreadable", DISPATCH)),
            Some(address) if self.context == context && address == descriptor && self.list_owner != 0 => Ok(()),
            Some(_) => Err(trace("pass_dispatch_identity", DISPATCH)),
        }
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
pub(super) struct State {
    binding: FieldState<Binding>,
    pass: Option<Pass>,
}

impl State {
    fn bind(&mut self, binding: FieldState<Binding>) {
        self.binding = binding;
        self.pass = None;
    }

    fn reaching(&self, context: u64, descriptor: u64) -> FieldState<Binding> {
        if matches!(self.binding, FieldState::Unseen) {
            return FieldState::Unseen;
        }
        let result = self.pass.ok_or(trace("no_reaching_pass_dispatch", DISPATCH))
            .and_then(|pass| pass.reaches(context, descriptor));
        match result {
            Ok(()) => self.binding,
            Err(why) => FieldState::Unreadable(why),
        }
    }
}

const ENTRY_HASH: u64 = 0x82d75a35aabe38aa;
const GPRS: Abi = Abi { xmm: 0, prologue_stack_bytes: 0 };

const fn fingerprint(rva: u32, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva: rva as u64, len, hash }
}

pub(super) const SITES: &[ReaderSite<State>] = &[
    ReaderSite { code: fingerprint(BIND, 6, ENTRY_HASH), abi: GPRS, handler: bind },
    ReaderSite { code: fingerprint(DISPATCH, 6, ENTRY_HASH), abi: GPRS, handler: dispatch },
];

pub(super) const CALLERS: &[Fingerprint] = &[
    // The spot, cascade and alternate cascade bind paths.
    fingerprint(0xa12ed1, 5, 0xe241791f4736eeb8),
    fingerprint(0xa136e8, 5, 0xafab8b4c412c45dd),
    fingerprint(0xa137f6, 5, 0xf18626b9e462a950),
    fingerprint(0xa1309c, 5, 0xe324325479c78857),
    fingerprint(0xa14063, 5, 0x2291077812ad5355),
    fingerprint(0xab60b2, 51, 0xf378626dcc2bad05),
    fingerprint(0xab6300, 15, 0xe8842fd459d3d6a2),
];

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

fn bind(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let binding = capture.read::<80>(args.gpr(6)).map(|bytes| {
        Binding::read(&bytes, |at| capture.read(at), |at| capture.read(at))
    }).ok_or(trace("bound_attachment_copy_unreadable", BIND));
    capture.apply(args.gpr(7), |state, _| state.bind(outcome(binding)))
}

fn dispatch(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let context = args.gpr(2);
    let encoder = capture.read::<8>(context).map(u64::from_le_bytes).ok_or(Loss::Encoder)?;
    let descriptors = context.checked_add(0x58)
        .and_then(|at| capture.read::<8>(at)).map(u64::from_le_bytes);
    let pass = Pass::new(context, args.gpr(6), args.gpr(1) as u32, descriptors);
    capture.apply(encoder, |state, _| state.pass = Some(pass))
}

const CONFIGURED: &str = "pass.attachments.configured";
const FLAGS: &str = "pass.attachments.flags";
const OWNER_BYTES: &str = "pass.attachments.owner_fields";
const EXTENT: &str = "pass.attachments.requested_extent";
const COLOR_FORMATS: &str = "color.formats";
const DEPTH_FORMAT: &str = "depth.format";
const ATTACHMENTS: &str = "pass.attachments";

const OWNER_UNREADABLE: TraceId = trace("attachment_owner_unreadable", BIND);

const fn field(name: &'static str, slot: Option<u8>, lower: LowerLeaf) -> Field {
    Field { name, slot, lower, source: Source::Title, face: None, next_rva: BIND, resolve: None }
}

const fn configured(slot: Option<u8>) -> Field {
    field(CONFIGURED, slot, LowerLeaf::Missing("no_configured_attachment_receipt"))
}

const fn owner_bytes(slot: Option<u8>) -> Field {
    field(OWNER_BYTES, slot, LowerLeaf::Missing("no_configured_owner_metadata_receipt"))
}

pub(super) const FIELDS: &[Field] = &[
    configured(Some(0)), configured(Some(1)), configured(Some(2)), configured(Some(3)),
    configured(Some(4)), configured(Some(5)), configured(Some(6)), configured(Some(7)),
    configured(None),
    owner_bytes(Some(0)), owner_bytes(Some(1)), owner_bytes(Some(2)), owner_bytes(Some(3)),
    owner_bytes(Some(4)), owner_bytes(Some(5)), owner_bytes(Some(6)), owner_bytes(Some(7)),
    owner_bytes(None),
    field(FLAGS, None, LowerLeaf::Missing("no_attachment_flags_receipt")),
    field(EXTENT, None, LowerLeaf::Missing("no_requested_attachment_extent_receipt")),
    field(COLOR_FORMATS, None, LowerLeaf::ColorFormats),
    field(DEPTH_FORMAT, None, LowerLeaf::DepthStencilFormat),
    field(ATTACHMENTS, None, LowerLeaf::Missing("no_effective_attachment_receipt")),
];

pub(super) fn project(field: &Field, state: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    let Some(state) = state else { return FieldState::Unseen };
    match state.reaching(member.walk.context, member.walk.descriptor) {
        FieldState::Read(binding) => project_binding(field, &binding),
        FieldState::Unreadable(reason) => FieldState::Unreadable(reason),
        _ => FieldState::Unseen,
    }
}

fn project_binding(field: &Field, binding: &Binding) -> FieldState<Value> {
    match field.name {
        CONFIGURED => FieldState::Read(Value::Address(binding.owner(field.slot).address)),
        OWNER_BYTES => {
            let owner = binding.owner(field.slot);
            // The configured address row distinguishes a hole from a present
            // owner whose four metadata bytes happen to be zero.
            if owner.address == 0 {
                return FieldState::Read(Value::U32(0));
            }
            outcome(owner.bytes.map(|bytes| {
                Value::U32(u32::from_le_bytes(bytes[..4].try_into().unwrap()))
            }).ok_or(OWNER_UNREADABLE))
        }
        FLAGS => FieldState::Read(Value::U32(binding.flags)),
        EXTENT => match binding.extent {
            FieldState::Read((width, height)) => FieldState::Read(Value::Extent(width, height)),
            FieldState::Unreadable(why) => FieldState::Unreadable(why),
            _ => FieldState::Unreadable(trace("attachment_extent_source", BIND)),
        },
        COLOR_FORMATS => outcome((|| {
            for owner in binding.colors {
                if owner.accepted_color()? {
                    return Err(trace("reaching_color_write_and_export_masks", 0xa84de0));
                }
            }
            Ok(Value::Formats([None; 8]))
        })()),
        DEPTH_FORMAT if binding.depth.address == 0 => FieldState::Read(Value::Format(None)),
        DEPTH_FORMAT => FieldState::Unreadable(trace("reaching_depth_aspects_and_tests", 0x911ab0)),
        _ => FieldState::Unreadable(trace("reaching_effective_attachments", DISPATCH)),
    }
}

const fn trace(reason: &'static str, next_rva: u32) -> TraceId {
    TraceId { reason, next_rva }
}

fn outcome<T>(value: Result<T, TraceId>) -> FieldState<T> {
    match value {
        Ok(value) => FieldState::Read(value),
        Err(why) => FieldState::Unreadable(why),
    }
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bound(colors: [u64; 8], depth: u64, flags: u32) -> Binding {
        let mut bytes = [0; 80];
        for (at, owner) in colors.into_iter().chain([depth]).enumerate() {
            bytes[at * 8..at * 8 + 8].copy_from_slice(&owner.to_le_bytes());
        }
        bytes[0x48..0x4c].copy_from_slice(&flags.to_le_bytes());
        Binding::read(&bytes, |at| (at != 0x360).then_some([8, 0, 2, 0, 0]), |_| Some([0; 8]))
    }

    fn leaf(name: &str, slot: Option<u8>, binding: &Binding) -> FieldState<Value> {
        let field = FIELDS.iter().find(|field| field.name == name && field.slot == slot).unwrap();
        project_binding(field, binding)
    }

    #[test]
    fn spot_and_cascade_use_the_bound_copy_in_dispatch_order() {
        let mut state = State::default();
        let spot = bound([0; 8], 0x100, 0x8000_0004);
        let cascade = bound([0; 8], 0x200, 0x4000_0008);
        for (index, binding) in [(0, spot), (3, cascade)] {
            state.bind(FieldState::Read(binding));
            assert_eq!(state.reaching(0x10, 0x2dd30), FieldState::Unreadable(
                trace("no_reaching_pass_dispatch", DISPATCH)));
            let pass = Pass::new(0x10, 0x50, index, Some(0x1000));
            state.pass = Some(pass);
            assert_eq!(state.reaching(0x10, 0x2dd30 + 0x28 * u64::from(index)), FieldState::Read(binding));
            assert!(matches!(state.reaching(0x20, pass.descriptor.unwrap()), FieldState::Unreadable(_)));
            assert_eq!(leaf(COLOR_FORMATS, None, &binding), FieldState::Read(Value::Formats([None; 8])));
        }
    }

    #[test]
    fn one_bind_reaches_two_walks_and_later_bind_keeps_the_earlier_copy() {
        let binding = bound([0; 8], 0x100, 0);
        let pass = Pass::new(0x10, 0x50, 0, Some(0x1000));
        let mut state = State { binding: FieldState::Read(binding), pass: Some(pass) };
        let first = state.reaching(0x10, 0x2dd30);
        let second = state.reaching(0x10, 0x2dd30);
        state.bind(FieldState::Read(bound([0; 8], 0x200, 0)));
        assert_eq!(first, FieldState::Read(binding));
        assert_eq!(second, first);
        assert_ne!(state.reaching(0x10, 0x2dd30), second);
    }

    #[test]
    fn holes_null_depth_failed_owner_and_duplicate_addresses_are_distinct() {
        let binding = bound([0x100, 0, 0x100, 0x300, 0, 0, 0, 0], 0, 0xdead_0000);
        assert_eq!(leaf(CONFIGURED, Some(2), &binding), FieldState::Read(Value::Address(0x100)));
        assert_eq!(leaf(CONFIGURED, Some(1), &binding), FieldState::Read(Value::Address(0)));
        assert_eq!(leaf(OWNER_BYTES, Some(3), &binding), FieldState::Unreadable(OWNER_UNREADABLE));
        assert_eq!(leaf(DEPTH_FORMAT, None, &binding), FieldState::Read(Value::Format(None)));
        assert_eq!(leaf(FLAGS, None, &binding), FieldState::Read(Value::U32(0xdead_0000)));
    }
}
