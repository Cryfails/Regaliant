//! Title attachment requests, frozen with the shared encoder versions.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::*};

use super::super::{game::TraceId, span, tables};
use super::sites::{self, Abi, Fingerprint, HookArgs, REGISTRATION_GENERATION};
use super::state::{self, Loss};
use super::types::{
    Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ObjectReceipts,
    Publication, ReceiptKey, ReaderSite, Source, Value,
};

const BIND: u32 = 0x912080;
const DISPATCH: u32 = 0xab6080;
const DERIVE: u32 = 0x8ff4e0;
const NORMALIZE: u32 = 0xaa4110;
const RETURN_VIEW: u32 = 0x8ffa5a;
const COLOR_INIT: u32 = 0x900568;
const DEPTH_INIT: u32 = 0x900788;
const RETIRE: u32 = 0x900bd0;
const ALTERNATE_VIEWPORT: u32 = 0x913f10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    address: u64,
    // Format, type, usage, AA and view flags, in title order.
    bytes: Option<[u8; 5]>,
    // The owner's own width and height at +0x264/+0x268, read at the bind.
    extent: Option<(u32, u32)>,
    view: ViewAtBind,
}

impl Owner {
    fn read(
        address: u64, read: &impl Fn(u64) -> Option<[u8; 5]>, extent: &impl Fn(u64) -> Option<[u8; 8]>,
        view: &impl Fn(u64) -> ViewAtBind,
    ) -> Self {
        let bytes = address.checked_add(0x60).filter(|_| address != 0).and_then(read);
        let extent = address.checked_add(0x264).filter(|_| address != 0).and_then(extent)
            .map(|bytes| (word(&bytes, 0), word(&bytes, 4)));
        let view = match bytes {
            None => ViewAtBind::Unknown,
            Some(bytes) => view(address).verify_owner(bytes),
        };
        Self { address, bytes, extent, view }
    }

    fn accepted_color(&self) -> Result<bool, TraceId> {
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
    // The depth owner's +0x250 extent when +913f10 would take its alternate
    // path (bit 5 of +0x1e3), `None` when it would not or no depth is bound.
    depth_alternate: FieldState<Option<(u32, u32)>>,
}

impl Binding {
    fn read(
        set: &[u8; 80], read_owner: impl Fn(u64) -> Option<[u8; 5]>,
        read_extent: impl Fn(u64) -> Option<[u8; 8]>, read_view: impl Fn(u64) -> ViewAtBind,
        read_alternate: impl Fn(u64) -> Option<Option<[u8; 4]>>,
    ) -> Self {
        let depth = Owner::read(qword(set, 0x40), &read_owner, &read_extent, &read_view);
        let mut colors = [depth; 8];
        for i in 0..colors.len() {
            let address = qword(set, 8 * i);
            // The same owner may be configured in more than one slot.
            colors[i] = if address == depth.address {
                depth
            } else if let Some(prior) = colors[..i].iter().find(|owner| owner.address == address) {
                *prior
            } else {
                Owner::read(address, &read_owner, &read_extent, &read_view)
            };
        }
        let depth_alternate = match depth.address {
            0 => FieldState::Read(None),
            address => match read_alternate(address) {
                Some(word) => FieldState::Read(word.map(|word| {
                    super::view_clear::alternate_extent(u32::from_le_bytes(word))
                })),
                None => FieldState::Unreadable(trace("alternate_depth_owner_unreadable", ALTERNATE_VIEWPORT)),
            },
        };
        let extent = (|| {
            // The setter takes its dimensions from the first usable color,
            // then from depth. The requested viewport is not rendering area.
            let mut target = depth;
            for owner in &colors {
                if owner.accepted_color()? {
                    target = *owner;
                    break;
                }
            }
            target.extent.ok_or(trace("attachment_extent_source", BIND))
        })();
        Self { colors, depth, flags: word(set, 0x48), extent: outcome(extent), depth_alternate }
    }

    /// Visits every owner the setter binds: each color slot with usage 1 or 3
    /// (a duplicate address once per slot) and a non-null depth.
    fn each_attached(&self, mut visit: impl FnMut(&Owner) -> Result<(), TraceId>) -> Result<(), TraceId> {
        for owner in &self.colors {
            if owner.accepted_color()? {
                visit(owner)?;
            }
        }
        if self.depth.address != 0 {
            visit(&self.depth)?;
        }
        Ok(())
    }

    /// One past the last color slot the setter binds.
    fn color_count(&self) -> Result<u8, TraceId> {
        let mut count = 0;
        for (slot, owner) in self.colors.iter().enumerate() {
            if owner.accepted_color()? {
                count = slot as u8 + 1;
            }
        }
        Ok(count)
    }

    /// The whole common extent of the bound owners. Vulkan needs one rendering
    /// area inside every attachment, so owners of different sizes refuse.
    fn area(&self) -> Result<(u32, u32), TraceId> {
        let mut area = None;
        self.each_attached(|owner| {
            let extent = owner.extent.ok_or(trace("attachment_extent_unreadable", BIND))?;
            match area {
                Some(seen) if seen != extent => Err(trace("bound_attachment_extents_differ", BIND)),
                _ => {
                    area = Some(extent);
                    Ok(())
                }
            }
        })?;
        match self.depth_alternate {
            // +913f10 sizes the viewport from +0x250 on this path, so both
            // title sources must name the same extent.
            FieldState::Read(Some(alternate)) if Some(alternate) != self.depth.extent => {
                return Err(trace("alternate_depth_extent_differs", ALTERNATE_VIEWPORT));
            }
            FieldState::Read(_) => {}
            FieldState::Unreadable(why) => return Err(why),
            FieldState::Unseen => return Err(trace("alternate_depth_owner_unreadable", ALTERNATE_VIEWPORT)),
            // The bind needs a known area now. A submission-time value
            // cannot establish that the alternate depth extent agrees.
            FieldState::AtSubmission => return Err(trace("alternate_depth_pending_submission", ALTERNATE_VIEWPORT)),
        }
        match area {
            None => Err(trace("no_bound_attachment_area", BIND)),
            Some((0, _) | (_, 0)) => Err(trace("zero_attachment_extent", BIND)),
            Some(extent) => Ok(extent),
        }
    }

    fn owner(&self, slot: Option<u8>) -> &Owner {
        match slot {
            Some(slot) => &self.colors[slot as usize],
            None => &self.depth,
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

super::state::version_fields!(
    binding: FieldState<Binding>,
    pass: Option<Pass>,
);

impl State {
    fn bind(&mut self, binding: FieldState<Binding>) {
        self.binding = binding;
        self.pass = None;
    }

    fn reaching(&self, context: u64, descriptor: u64) -> FieldState<&Binding> {
        if matches!(self.binding, FieldState::Unseen) {
            return FieldState::Unseen;
        }
        let result = self.pass.ok_or(trace("no_reaching_pass_dispatch", DISPATCH))
            .and_then(|pass| pass.reaches(context, descriptor));
        match result {
            Ok(()) => match &self.binding {
                FieldState::Read(binding) => FieldState::Read(binding),
                FieldState::Unreadable(why) => FieldState::Unreadable(*why),
                _ => FieldState::Unseen,
            },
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
    ReaderSite { code: fingerprint(DERIVE, 6, ENTRY_HASH), abi: GPRS, handler: start_view },
    ReaderSite { code: fingerprint(NORMALIZE, 6, ENTRY_HASH), abi: GPRS, handler: normalize_view },
    ReaderSite { code: fingerprint(RETURN_VIEW, 7, 0xe655872d0f248cdf), abi: GPRS, handler: return_view },
    ReaderSite { code: fingerprint(COLOR_INIT, 7, 0x064a4437715e4b22), abi: GPRS, handler: publish_color },
    ReaderSite { code: fingerprint(DEPTH_INIT, 7, 0x064a4437715e4b22), abi: GPRS, handler: publish_depth },
    ReaderSite { code: fingerprint(RETIRE, 5, 0x0c3a1f7669bc43c3), abi: GPRS, handler: retire_view },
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
    fingerprint(0x9120a9, 47, 0xa276f79b1a94de72),
    fingerprint(0x912429, 58, 0x42ffe8e37a206f14),
    fingerprint(0x8ff4f8, 22, 0xff168c8cae746103),
    fingerprint(0xaa411b, 256, 0xe137bcfa2d0bcfd6),
    fingerprint(0x8ff752, 17, 0xfa54b9e78146364a),
    fingerprint(0x8ff8ef, 18, 0x1616ece260d04da4),
    fingerprint(0x8ffabf, 143, 0xf22b12243c8c71ae),
    fingerprint(0x9000d7, 32, 0x7d90e1528520be6c),
    fingerprint(0x900131, 54, 0xd6a2ef57eec7d836),
    fingerprint(0x900524, 58, 0x70f82a8af7ead126),
    fingerprint(0x9002a4, 29, 0x0edb6b7163c376e5),
    fingerprint(0x90076b, 29, 0xa384e55012c67973),
    fingerprint(0x900d60, 17, 0xa5c123ec12c927f9),
    fingerprint(0x1d16ca0, 32, 0x26f48575946d57a3),
    fingerprint(0x1d1d4e0, 220, 0x3b5ff250b2652e4b),
    fingerprint(0x250e500, 240, 0xc5f29a29d7a60387),
    fingerprint(0x250e670, 120, 0xfb58a185592be7cb),
    fingerprint(0x2556010, 1464, 0xb46cd1a65b4ec898),
    fingerprint(0x25565d0, 610, 0x856a6ee75294d146),
    fingerprint(0x2557720, 64, 0x672e98a7052156da),
];

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture)
}

fn bind(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let mapping = mapping();
    let binding = capture.read::<80>(args.gpr(6)).map(|bytes| {
        Binding::read(&bytes, |at| capture.read(at), |at| capture.read(at), |address| {
            VIEWS.get().map_or(ViewAtBind::Unknown, |views| {
                views.bound(address, args.epoch, mapping)
            })
        }, |owner| {
            // One byte, and four more only when +913f10 would take that path.
            let [flags] = capture.read::<1>(owner.checked_add(0x1e3)?)?;
            if flags & 0x20 == 0 {
                return Some(None);
            }
            capture.read::<4>(owner.checked_add(0x250)?).map(Some)
        })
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DepthInputs {
    z: u32,
    stencil: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewFormat {
    Color(ColorInputs),
    Depth(DepthInputs),
    Unreadable(TraceId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NormalizedView {
    parent: u64,
    words: [u32; 8],
}

impl NormalizedView {
    fn format(self, inherited: ViewFormat) -> ViewFormat {
        let [flags, _, _, _, _, _, variant, format] = self.words;
        if flags & 1 == 0 {
            return inherited;
        }
        match inherited {
            ViewFormat::Color(parent) => {
                // +8ff752 recodes layout and number on this path. Component
                // swap still comes from the earlier view.
                let replacement = u8::try_from(format).ok().filter(|_| variant <= 1)
                    .and_then(|fmt| primary_inputs(fmt, variant == 1).ok());
                match replacement {
                    Some(inputs) => ViewFormat::Color(ColorInputs { swap: parent.swap, ..inputs }),
                    None => ViewFormat::Unreadable(trace("derived_color_format_selector", RETURN_VIEW)),
                }
            }
            ViewFormat::Depth(_) => ViewFormat::Unreadable(trace("derived_depth_format_override", 0x8ff951)),
            ViewFormat::Unreadable(_) => inherited,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct View {
    owner: [u8; 5],
    format: ViewFormat,
    derived: Option<NormalizedView>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewAtBind {
    Unknown,
    Read(View),
    Unreadable(TraceId),
}

impl ViewAtBind {
    fn verify_owner(self, owner: [u8; 5]) -> Self {
        if let Self::Read(view) = self
            && (view.owner[..4] != owner[..4] || (view.owner[4] ^ owner[4]) & 2 != 0)
        {
            return Self::Unreadable(trace("attachment_owner_republished", BIND));
        }
        self
    }

    fn read(self) -> Result<View, TraceId> {
        match self {
            Self::Unknown => Err(trace("unknown_since_enable", DERIVE)),
            Self::Unreadable(why) => Err(why),
            Self::Read(view) => Ok(view),
        }
    }
}

#[derive(Clone, Copy)]
struct ViewHead {
    address: u64,
    epoch: u64,
    mapping: u64,
    loss: u64,
    publication: Option<Publication>,
    witnessed_epoch: u64,
}

#[derive(Clone, Copy)]
struct PendingView {
    frame: u64,
    epoch: u64,
    mapping: u64,
    producer: u64,
    loss: u64,
    parent: u64,
    parent_version: Option<Publication>,
    request: u64,
    bytes: [u8; 32],
    normalized: bool,
}

const VIEW_SLOTS: usize = 1024;
pub(super) const REGISTRATION_CAPACITY: usize = VIEW_SLOTS;
const PENDING_SLOTS: usize = 128;

struct ViewBook {
    records: ObjectReceipts<View, VIEW_SLOTS>,
    heads: Box<[span::Mailbox<Option<ViewHead>>]>,
    pending: Box<[span::Mailbox<Option<PendingView>>]>,
    loss: AtomicU64,
}

impl ViewBook {
    fn new() -> Self {
        Self::with_pending(PENDING_SLOTS)
    }

    fn with_pending(pending: usize) -> Self {
        Self {
            records: ObjectReceipts::new(),
            heads: (0..VIEW_SLOTS).map(|_| state::occupied_slot(None)).collect(),
            pending: (0..pending).map(|_| state::occupied_slot(None)).collect(),
            loss: AtomicU64::new(0),
        }
    }

    fn edit_head(
        &self, address: u64, edit: impl FnOnce(&mut Option<ViewHead>) -> Result<(), Loss>,
    ) -> Result<(), Loss> {
        self.heads[(address >> 3) as usize % VIEW_SLOTS].try_update(edit).unwrap_or_else(|| {
            // A missed publish or retirement could leave an older generation
            // under this address. Its receipt can no longer count.
            self.loss.fetch_add(1, AcqRel);
            Err(Loss::Busy)
        })
    }

    fn publish(&self, address: u64, epoch: u64, mapping: u64, view: View) -> Result<(), Loss> {
        self.publish_with_stats(address, epoch, mapping, view, None)
    }

    fn publish_with_stats(
        &self, address: u64, epoch: u64, mapping: u64, view: View, registration: Option<(&HookArgs<'_>, u64)>,
    ) -> Result<(), Loss> {
        self.edit_head(address, |head| {
            let loss = self.loss.load(Acquire);
            if head.is_some_and(|old| old.epoch > epoch) {
                return Err(Loss::Generation);
            }
            let publication = self.records.create(address, ReceiptKey { generation: epoch, mapping }, view)?;
            let witnessed_epoch = if let Some((args, window)) = registration {
                args.registered(1, head.is_none_or(|old| old.publication.is_none()));
                window
            } else {
                epoch
            };
            *head = Some(ViewHead { address, epoch, mapping, loss, publication: Some(publication), witnessed_epoch });
            Ok(())
        })
    }

    fn publish_replacement(
        &self, address: u64, window: u64, publish: impl FnOnce() -> Result<(), Loss>,
    ) -> Result<(), Loss> {
        if window == 0 { return publish(); }
        // Keep the view head claimed while publishing, so a later tombstone
        // cannot be cleared by the earlier replacement.
        self.edit_head(address, |head| {
            publish()?;
            if head.is_some_and(|old| {
                old.address == address && old.epoch <= window && old.publication.is_none()
            }) {
                *head = None;
            }
            Ok(())
        })
    }

    fn retire(&self, address: u64, epoch: u64, mapping: u64) -> Result<(), Loss> {
        self.edit_head(address, |slot| {
            if let Some(head) = slot.as_mut().filter(|head| head.address == address && head.epoch == epoch) {
                if let Some(publication) = head.publication.take() {
                    if epoch == REGISTRATION_GENERATION {
                        sites::remove_registration_entry();
                    }
                    self.records.retire(publication.object, ReceiptKey { generation: epoch, mapping: head.mapping })?;
                }
            } else if epoch != REGISTRATION_GENERATION && slot.is_none_or(|head| head.epoch < epoch) {
                *slot = Some(ViewHead {
                    address, epoch, mapping, loss: self.loss.load(Acquire), publication: None, witnessed_epoch: epoch,
                });
            }
            Ok(())
        })
    }

    fn lookup(&self, address: u64, epoch: u64, mapping: u64) -> Result<Option<(Publication, View)>, TraceId> {
        self.lookup_in(address, epoch, epoch, mapping)
    }

    fn lookup_in(
        &self, address: u64, generation: u64, epoch: u64, mapping: u64,
    ) -> Result<Option<(Publication, View)>, TraceId> {
        let head = &self.heads[(address >> 3) as usize % VIEW_SLOTS];
        head.try_update(|slot| {
            let Some(head) = slot.filter(|head| head.epoch == generation) else {
                return Ok(None);
            };
            if head.address != address {
                return Err(trace("attachment_view_slot_collision", DERIVE));
            }
            let registered = generation == REGISTRATION_GENERATION;
            if head.mapping != mapping {
                if registered { sites::registration_remap(); }
                return Err(trace("attachment_view_mapping_lifetime", DERIVE));
            }
            let Some(publication) = head.publication else {
                if registered { sites::registration_stale(); }
                return Err(trace("attachment_view_retired", RETIRE));
            };
            if head.loss != self.loss.load(Acquire) {
                if registered { sites::registration_stale(); }
                return Err(trace("attachment_view_observation_lost", DERIVE));
            }
            // +900bd0 destroys targets and derived views, and is window-gated.
            // Its steady hits preclude adding it to registration. A target has
            // continuous retire coverage only within its initialization window.
            if registered && head.witnessed_epoch != epoch {
                sites::registration_stale();
                return Err(trace("attachment_target_retire_unobserved", RETIRE));
            }
            self.records.read(publication, epoch, mapping).map(|view| Some((publication, view)))
                .map_err(|why| trace(why.name(), DERIVE))
        }).unwrap_or_else(|| Err(trace("attachment_view_observation_busy", DERIVE)))
    }

    fn lookup_view(&self, address: u64, epoch: u64, mapping: u64) -> Result<Option<(Publication, View)>, TraceId> {
        match self.lookup(address, epoch, mapping)? {
            Some(entry) => Ok(Some(entry)),
            None => TARGETS.get().map_or(Ok(None), |targets|
                targets.lookup_in(address, REGISTRATION_GENERATION, epoch, mapping)),
        }
    }

    fn bound(&self, address: u64, epoch: u64, mapping: u64) -> ViewAtBind {
        match self.lookup_view(address, epoch, mapping) {
            Ok(Some((_, view))) => ViewAtBind::Read(view),
            Ok(None) => ViewAtBind::Unknown,
            Err(why) => ViewAtBind::Unreadable(why),
        }
    }

    fn edit_pending<R>(
        &self, frame: u64, edit: impl FnOnce(&mut Option<PendingView>) -> Result<R, Loss>,
    ) -> Result<R, Loss> {
        let index = (frame >> 4) as usize % PENDING_SLOTS;
        self.pending[index].try_update(edit).unwrap_or_else(|| {
            self.loss.fetch_add(1, AcqRel);
            Err(Loss::Busy)
        })
    }
}

static VIEWS: OnceLock<ViewBook> = OnceLock::new();
static TARGETS: OnceLock<ViewBook> = OnceLock::new();

pub(super) fn memory_usage() -> (super::super::memory::Usage, super::super::memory::Usage) {
    let usage = |book: &OnceLock<ViewBook>| book.get().map_or_else(Default::default, |book| {
        book.records.memory_usage(size_of_val(&*book.heads) + size_of_val(&*book.pending))
    });
    (usage(&VIEWS), usage(&TARGETS))
}
pub(super) fn install() {
    VIEWS.get_or_init(ViewBook::new);
    TARGETS.get_or_init(|| ViewBook::with_pending(0));
}

fn views() -> Result<&'static ViewBook, Loss> {
    VIEWS.get().ok_or(Loss::Generation)
}

fn mapping() -> u64 {
    crate::mem::MAP_GEN.load(Acquire)
}

fn view_observation(args: &HookArgs<'_>, run: impl FnOnce() -> Result<(), Loss>) -> Result<(), CaptureFailure> {
    if let Err(why) = run() {
        // A view receipt cannot invalidate the independent configured bind.
        if args.epoch == REGISTRATION_GENERATION {
            if why == Loss::Full { sites::registration_full(); }
        } else {
            super::metrics::note_loss(args.epoch, why, args.site);
        }
    }
    Ok(())
}

fn start_view(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    view_observation(args, || {
        let frame = args.entry_rsp().and_then(|rsp| rsp.checked_sub(8)).ok_or(Loss::Writer)?;
        let producer = span::producer().ok_or(Loss::Writer)?;
        let book = views()?;
        let mapping = mapping();
        let parent = args.gpr(7);
        let request = args.gpr(6);
        book.edit_pending(frame, |slot| {
            if slot.is_some_and(|old| old.epoch > args.epoch
                || (old.epoch == args.epoch && old.frame != frame))
            {
                return Err(Loss::Full);
            }
            // An unreadable input still replaces any older observation of
            // this frame, so a reused stack cannot publish stale evidence.
            *slot = None;
            let bytes = capture.read(request).ok_or(Loss::Mapping)?;
            let parent_version = book.lookup_view(parent, args.epoch, mapping).ok()
                .flatten().map(|(publication, _)| publication);
            *slot = Some(PendingView {
                frame, epoch: args.epoch, mapping, producer,
                loss: book.loss.load(Acquire), parent, parent_version, request, bytes, normalized: false,
            });
            Ok(())
        })
    })
}

fn normalize_view(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    view_observation(args, || {
        let Some(book) = VIEWS.get() else { return Ok(()) };
        let frame = args.gpr(7).checked_add(0x50).ok_or(Loss::Writer)?;
        // +8ff4e0 pushes RBP and five registers and reserves 0x38 bytes.
        // The call at +8ff509 has this output local and return stack position.
        if frame.checked_sub(0x68) != args.entry_rsp() {
            return Ok(());
        }
        let producer = span::producer();
        book.edit_pending(frame, |slot| {
            let Some(pending) = slot.as_mut().filter(|row| {
                row.frame == frame && row.epoch == args.epoch && Some(row.producer) == producer
                    && row.parent == args.gpr(2) && row.request == args.gpr(6)
            }) else { return Ok(()) };
            pending.normalized = capture.read(pending.request) == Some(pending.bytes);
            if pending.normalized { Ok(()) } else { Err(Loss::Mapping) }
        })
    })
}

fn view_replacement(args: &HookArgs<'_>, run: impl FnOnce() -> Result<(), Loss>) -> Result<(), CaptureFailure> {
    view_observation(args, || {
        run().inspect_err(|_| {
            let book = if args.epoch == REGISTRATION_GENERATION { TARGETS.get() } else { VIEWS.get() };
            if let Some(book) = book {
                // The title may already have replaced this object at the same address.
                let _ = book.retire(args.gpr(3), args.epoch, mapping());
            }
        })
    })
}

fn return_view(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    view_replacement(args, || {
        let book = views()?;
        let frame = args.gpr(5);
        let producer = span::producer();
        let map = mapping();
        let pending = book.edit_pending(frame, |slot| {
            if slot.is_some_and(|row| row.frame == frame && row.epoch == args.epoch) {
                Ok(slot.take().unwrap())
            } else {
                Err(Loss::MissedObservation)
            }
        })?;
        if !pending.normalized || Some(pending.producer) != producer || pending.parent != args.gpr(14)
            || pending.mapping != map || pending.loss != book.loss.load(Acquire)
        {
            return Err(Loss::MissedObservation);
        }
        let bytes = frame.checked_sub(0x50)
            .and_then(|at| capture.read::<32>(at)).ok_or(Loss::Mapping)?;
        let address = args.gpr(3);
        let owner = read_owner(capture, address)?;
        let normalized = NormalizedView {
            parent: pending.parent,
            words: std::array::from_fn(|i| word(&bytes, i * 4)),
        };
        let parent_format = match book.lookup_view(pending.parent, args.epoch, map) {
            Ok(Some((proof, parent))) if Some(proof) == pending.parent_version => parent.format,
            Err(why) => ViewFormat::Unreadable(why),
            _ => ViewFormat::Unreadable(trace("derived_view_parent_generation", DERIVE)),
        };
        book.publish(address, args.epoch, map, View {
            owner, format: normalized.format(parent_format), derived: Some(normalized),
        })
    })
}

fn publish_primary(args: &HookArgs<'_>, window: u64, mapping: u64, view: View) -> Result<(), Loss> {
    let address = args.gpr(3);
    let targets = TARGETS.get().ok_or(Loss::Generation)?;
    views()?.publish_replacement(address, window, || {
        targets.publish_with_stats(address, args.epoch, mapping, view, Some((args, window)))
    })
}

fn publish_color(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let window = sites::epoch();
    view_replacement(args, || {
        let map = capture.mapping();
        if args.gpr(0) as u32 != 0 {
            return Ok(());
        }
        let address = args.gpr(3);
        let owner = read_owner(capture, address)?;
        let [format, _, _, _, flags] = owner;
        let format = match primary_inputs(format, flags & 2 != 0) {
            Ok(inputs) => ViewFormat::Color(inputs),
            Err(why) => ViewFormat::Unreadable(why),
        };
        publish_primary(args, window, map, View { owner, format, derived: None })
    })
}

fn publish_depth(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let window = sites::epoch();
    view_replacement(args, || {
        let map = capture.mapping();
        if args.gpr(0) as u32 != 0 {
            return Ok(());
        }
        // The title populated these two selectors before calling AGC.
        let bytes = args.gpr(5).checked_sub(0x58)
            .and_then(|at| capture.read::<8>(at)).ok_or(Loss::Mapping)?;
        let (z, stencil) = (word(&bytes, 0), word(&bytes, 4));
        let format = if z <= 3 && stencil <= 1 {
            ViewFormat::Depth(DepthInputs { z, stencil: stencil == 1 })
        } else {
            ViewFormat::Unreadable(trace("depth_stencil_format_selector", DEPTH_INIT))
        };
        let address = args.gpr(3);
        let owner = read_owner(capture, address)?;
        publish_primary(args, window, map, View { owner, format, derived: None })
    })
}

fn retire_view(args: &HookArgs<'_>, _: &Capture<State>) -> Result<(), CaptureFailure> {
    view_observation(args, || {
        let address = args.gpr(7);
        let mapping = mapping();
        let retired = views()?.retire(address, args.epoch, mapping);
        let target_retired = TARGETS.get().ok_or(Loss::Generation)?
            .retire(address, REGISTRATION_GENERATION, mapping);
        retired.and(target_retired)
    })
}

fn read_owner(capture: &Capture<State>, address: u64) -> Result<[u8; 5], Loss> {
    address.checked_add(0x60).filter(|_| address != 0)
        .and_then(|at| capture.read(at)).ok_or(Loss::Mapping)
}

const CONFIGURED: &str = "pass.attachments.configured";
const FLAGS: &str = "pass.attachments.flags";
const OWNER_BYTES: &str = "pass.attachments.owner_fields";
const EXTENT: &str = "pass.attachments.requested_extent";
const COLOR_FORMATS: &str = "color.formats";
const DEPTH_FORMAT: &str = "depth.format";
const EFFECTIVE_COLORS: &str = "pass.attachments.color.effective_formats";
const EFFECTIVE_DEPTH: &str = "pass.attachments.depth.effective_format";
const ATTACHMENTS: &str = "pass.attachments";
const COLOR_INPUTS: &str = "pass.attachments.color.configured_inputs";
const COLOR_NUMBER_CLASS: &str = "color.number_class";
const CONFIGURED_COLOR_FORMAT: &str = "pass.attachments.color.configured_format";
const CONFIGURED_DEPTH_FORMAT: &str = "pass.attachments.depth.configured_format";
const CONFIGURED_DEPTH_ASPECTS: &str = "pass.attachments.depth.configured_aspects";
const VIEW_PARENT: &str = "pass.attachments.configured.view_parent";
const VIEW_MIPS: &str = "pass.attachments.configured.view_mips";
const VIEW_LAYERS: &str = "pass.attachments.configured.view_layers";
const VIEW_FACE: &str = "pass.attachments.configured.view_cube_face";
const BACKING: &str = "pass.attachments.backing";
const AREA: &str = "pass.attachments.area";
const SAMPLES: &str = "pass.attachments.samples";
const RESOLVE: &str = "pass.attachments.resolve";
const LOAD_STORE: &str = "pass.attachments.load_store";
const CLEARS: &str = "pass.attachments.clears";
const COLOR_COUNT: &str = "pass.attachments.color_count";
const LAYERS: &str = "pass.attachments.layers";

const OWNER_UNREADABLE: TraceId = trace("attachment_owner_unreadable", BIND);
const NO_COLOR: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ColorInputs {
    layout: u32,
    number: u32,
    swap: Option<u32>,
}

impl ColorInputs {
    const fn new(layout: u32, number: u32, swap: Option<u32>) -> Self {
        Self { layout, number, swap }
    }

    fn swap(self) -> Result<u32, TraceId> {
        self.swap.ok_or(trace("owner_swizzle_not_color_swap", 0x1d1d4e0))
    }

    fn format(self) -> Result<i32, TraceId> {
        tables::color_format(self.layout, self.number, self.swap()?)
            .map(|format| format.as_raw())
            .map_err(|_| trace("owner_color_selector_not_in_a5", 0x8ffb0d))
    }

    fn number_class(self) -> u32 {
        match self.number {
            4 => 2,
            5 => 1,
            _ => 0,
        }
    }
}

pub(in crate::gpu::native_pass) fn packet_color_formats(
    colours: [u64; 8], owners: [[u8; 2]; 9], set_flags: u32,
) -> Option<[Option<i32>; 8]> {
    let mut formats = [None; 8];
    for (i, address) in colours.into_iter().enumerate() {
        let [format, usage] = owners[i];
        if address != 0 && usage | 2 == 3 {
            formats[i] = Some(primary_inputs(format, set_flags & 1 != 0).ok()?.format().ok()?);
        }
    }
    Some(formats)
}

fn primary_inputs(format: u8, variant: bool) -> Result<ColorInputs, TraceId> {
    // The color target constructor called at +900162 selects the AGC
    // data-format enum (+250e500) and swizzle (+250e670) at +8ffb0d.
    // +1d16ca0 maps that enum to layout and number. +1d1d4e0 chooses the
    // first matching channel-count swizzle in +2557720, or refuses it.
    let std = Some(0);
    let srgb = if variant { 6 } else { 0 };
    let signed = u32::from(variant);
    let (layout, number, swap) = match format {
        0 => (10, srgb, std),
        1 => (12, 7, std),
        2 => (12, 0, std),
        3 => (4, 7, None),
        4 => (4, 4, std),
        5 => (2, 7, std),
        6 => (4, 4, None),
        7 => (5, 4, None),
        8 | 9 => (4, 7, std),
        10 => (2, 7, std),
        11 => (35, srgb, std),
        12 => (36, srgb, std),
        13 => (37, srgb, std),
        14 => (38, signed, std),
        15 => (39, signed, std),
        16 => (40, 0, std),
        17 => (41, srgb, std),
        18 => (14, 7, std),
        19 => (1, 0, std),
        20 => (9, 0, std),
        21 => (5, 7, std),
        22 => (6, 7, std),
        23 => (1, 4, None),
        24 => (11, 7, std),
        25 => (11, 4, std),
        26 => (9, 0, Some(1)),
        27 => (3, 0, std),
        28 => (14, 4, std),
        29 => (2, 0, std),
        _ => return Err(trace("owner_color_format_enum", 0x8ffb0d)),
    };
    Ok(ColorInputs::new(layout, number, swap))
}

const fn field(name: &'static str, slot: Option<u8>, lower: LowerLeaf) -> Field {
    Field { name, slot, lower, source: Source::Title, face: None, next_rva: BIND, resolve: None }
}

const fn configured(slot: Option<u8>) -> Field {
    field(CONFIGURED, slot, LowerLeaf::Missing("no_configured_attachment_receipt"))
}

const fn owner_bytes(slot: Option<u8>) -> Field {
    field(OWNER_BYTES, slot, LowerLeaf::Missing("no_configured_owner_metadata_receipt"))
}

const fn owner_rows<const N: usize>(name: &'static str, reason: &'static str) -> [Field; N] {
    let mut rows = [field(name, None, LowerLeaf::Missing(reason)); N];
    let mut slot = 0;
    while slot < 8 && slot < rows.len() {
        rows[slot].slot = Some(slot as u8);
        slot += 1;
    }
    rows
}

const BASE_FIELDS: &[Field] = &[
    configured(Some(0)), configured(Some(1)), configured(Some(2)), configured(Some(3)),
    configured(Some(4)), configured(Some(5)), configured(Some(6)), configured(Some(7)),
    configured(None),
    owner_bytes(Some(0)), owner_bytes(Some(1)), owner_bytes(Some(2)), owner_bytes(Some(3)),
    owner_bytes(Some(4)), owner_bytes(Some(5)), owner_bytes(Some(6)), owner_bytes(Some(7)),
    owner_bytes(None),
    field(FLAGS, None, LowerLeaf::Missing("no_attachment_flags_receipt")),
    field(EXTENT, None, LowerLeaf::Missing("no_requested_attachment_extent_receipt")),
    field(COLOR_FORMATS, None, LowerLeaf::Missing("no_configured_color_enum_receipt")),
    field(DEPTH_FORMAT, None, LowerLeaf::Missing("no_configured_depth_enum_receipt")),
    field(EFFECTIVE_COLORS, None, LowerLeaf::ColorFormats),
    field(EFFECTIVE_DEPTH, None, LowerLeaf::DepthStencilFormat),
    field(ATTACHMENTS, None, LowerLeaf::Missing("no_effective_attachment_receipt")),
    field(CONFIGURED_DEPTH_FORMAT, None, LowerLeaf::Missing("no_configured_depth_format_receipt")),
    field(CONFIGURED_DEPTH_ASPECTS, None, LowerLeaf::Missing("no_configured_depth_aspect_receipt")),
    field(AREA, None, LowerLeaf::RenderingExtent),
    field(SAMPLES, None, LowerLeaf::Missing("no_effective_sample_receipt")),
    field(RESOLVE, None, LowerLeaf::Missing("no_resolve_receipt")),
    field(LOAD_STORE, None, LowerLeaf::Missing("no_load_store_receipt")),
    field(CLEARS, None, LowerLeaf::Missing("no_ordered_clear_receipt")),
    field(COLOR_COUNT, None, LowerLeaf::Missing("no_color_count_receipt")),
    field(LAYERS, None, LowerLeaf::Missing("no_rendering_layer_receipt")),
    Field { source: Source::CardData, ..field(BACKING, None, LowerLeaf::Missing("no_attachment_backing_receipt")) },
];

const COLOR_FIELDS: [[Field; 8]; 3] = [
    owner_rows(COLOR_INPUTS, "no_color_input_receipt"),
    owner_rows(COLOR_NUMBER_CLASS, "no_mrt_number_class_receipt"),
    owner_rows(CONFIGURED_COLOR_FORMAT, "no_configured_color_format_receipt"),
];

const VIEW_FIELDS: [[Field; 9]; 4] = [
    owner_rows(VIEW_PARENT, "no_view_parent_receipt"),
    owner_rows(VIEW_MIPS, "no_view_mip_range_receipt"),
    owner_rows(VIEW_LAYERS, "no_view_layer_range_receipt"),
    owner_rows(VIEW_FACE, "no_view_cube_face_receipt"),
];

const FIELD_COUNT: usize = BASE_FIELDS.len() + COLOR_FIELDS.len() * 8 + VIEW_FIELDS.len() * 9;

const fn all_fields() -> [Field; FIELD_COUNT] {
    let mut fields = [BASE_FIELDS[0]; FIELD_COUNT];
    let mut i = 0;
    while i < BASE_FIELDS.len() {
        fields[i] = BASE_FIELDS[i];
        i += 1;
    }
    let mut j = 0;
    while j < COLOR_FIELDS.len() * 8 {
        fields[i + j] = COLOR_FIELDS[j / 8][j % 8];
        j += 1;
    }
    i += j;
    j = 0;
    while j < VIEW_FIELDS.len() * 9 {
        fields[i + j] = VIEW_FIELDS[j / 9][j % 9];
        j += 1;
    }
    fields
}

pub(super) const FIELDS: &[Field] = &all_fields();

pub(super) fn project(field: &Field, state: Option<&State>, member: &FrozenMember<'_>) -> FieldState<Value> {
    let Some(state) = state else { return FieldState::Unseen };
    match state.reaching(member.walk.context, member.walk.descriptor) {
        FieldState::Read(binding) => project_binding(field, binding),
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
            let mut formats = [None; 8];
            for (value, owner) in formats.iter_mut().zip(&binding.colors) {
                *value = owner_format(owner)?;
            }
            Ok(Value::Formats(formats))
        })()),
        DEPTH_FORMAT => outcome(owner_format(&binding.depth).map(Value::Format)),
        EFFECTIVE_COLORS => outcome(effective_colors(binding)),
        COLOR_INPUTS | COLOR_NUMBER_CLASS | CONFIGURED_COLOR_FORMAT => outcome((|| {
            let owner = binding.owner(field.slot);
            if !owner.accepted_color()? {
                // This encoding reserves a value for an absent configured
                // color. It does not assert a console reset value.
                return Ok(if field.name == CONFIGURED_COLOR_FORMAT {
                    Value::Format(None)
                } else {
                    Value::U32(NO_COLOR)
                });
            }
            if binding.flags & 1 != 0 {
                return Err(trace("alternate_color_view_format_source", 0x8ff44f));
            }
            let inputs = match owner.view.read()?.format {
                ViewFormat::Color(inputs) => inputs,
                ViewFormat::Unreadable(why) => return Err(why),
                ViewFormat::Depth(_) => return Err(trace("owner_color_construction_path", COLOR_INIT)),
            };
            match field.name {
                COLOR_NUMBER_CLASS => Ok(Value::U32(inputs.number_class())),
                COLOR_INPUTS => Ok(Value::U32(tables::color_selector(inputs.layout, inputs.number, inputs.swap()?))),
                _ => Ok(Value::Format(Some(inputs.format()?))),
            }
        })()),
        EFFECTIVE_DEPTH if binding.depth.address == 0 => FieldState::Read(Value::Format(None)),
        EFFECTIVE_DEPTH => outcome(depth_inputs(&binding.depth).and_then(|_| {
            Err(trace("reaching_depth_aspects_tests_and_clears", 0x911ab0))
        })),
        CONFIGURED_DEPTH_FORMAT if binding.depth.address == 0 => FieldState::Read(Value::Format(None)),
        CONFIGURED_DEPTH_FORMAT => outcome(depth_inputs(&binding.depth).and_then(|inputs| {
            tables::depth_format(inputs.z, inputs.stencil).map(|format| Value::Format(Some(format.as_raw())))
                .map_err(|_| trace("owner_depth_selector_not_in_a5", DEPTH_INIT))
        })),
        CONFIGURED_DEPTH_ASPECTS if binding.depth.address == 0 => FieldState::Read(Value::U32(0)),
        CONFIGURED_DEPTH_ASPECTS => outcome(depth_inputs(&binding.depth).map(|inputs| {
            let mut aspects = ash::vk::ImageAspectFlags::empty();
            if inputs.z != 0 {
                aspects |= ash::vk::ImageAspectFlags::DEPTH;
            }
            if inputs.stencil {
                aspects |= ash::vk::ImageAspectFlags::STENCIL;
            }
            Value::U32(aspects.as_raw())
        })),
        VIEW_PARENT | VIEW_MIPS | VIEW_LAYERS | VIEW_FACE => outcome(configured_view(field, binding)),
        ATTACHMENTS if binding.depth.address == 0 => outcome(effective_colors(binding).map(|_| EMPTY_SET)),
        ATTACHMENTS => FieldState::Unreadable(trace("reaching_effective_attachments", DISPATCH)),
        BACKING => FieldState::Unreadable(trace("reaching_attachment_backing_version", RETURN_VIEW)),
        AREA => outcome(binding.area().map(|(width, height)| Value::Extent(width, height))),
        COLOR_COUNT => outcome(binding.color_count().map(|count| Value::U32(count.into()))),
        SAMPLES => outcome(samples(binding)),
        LAYERS => outcome(layers(binding)),
        // The bound set has eight colors, depth and flags and no resolve
        // member. A title resolve is its own later operation, not this pass.
        RESOLVE => outcome(binding.color_count().map(|_| Value::Bool(false))),
        // Title targets are plain memory that a pass neither discards nor
        // replaces, so the native pass keeps prior contents and its writes.
        // Clears stay ordered events inside the pass. The recorder still has
        // to prove each image holds the real prior bytes before it loads.
        LOAD_STORE => outcome(binding.color_count().map(|_| {
            Value::U32(pack_load_store(ash::vk::AttachmentLoadOp::LOAD, ash::vk::AttachmentStoreOp::STORE))
        })),
        CLEARS => FieldState::Unreadable(trace("reaching_ordered_clear_events", 0x9133f0)),
        _ => FieldState::Unreadable(trace("unknown_pass_field", BIND)),
    }
}

fn owner_format(owner: &Owner) -> Result<Option<i32>, TraceId> {
    if owner.address == 0 {
        return Ok(None);
    }
    owner.bytes.map(|bytes| Some(i32::from(bytes[0]))).ok_or(OWNER_UNREADABLE)
}

fn effective_colors(binding: &Binding) -> Result<Value, TraceId> {
    let mut present = false;
    for (slot, owner) in binding.colors.iter().enumerate() {
        if !owner.accepted_color()? {
            continue;
        }
        if binding.colors[..slot].iter().any(|prior| prior.address == owner.address) {
            return Err(trace("duplicate_effective_view_identity", RETURN_VIEW));
        }
        present = true;
    }
    if present {
        Err(trace("reaching_color_write_and_export_masks", 0xa84de0))
    } else {
        Ok(Value::Formats([None; 8]))
    }
}

fn depth_inputs(owner: &Owner) -> Result<DepthInputs, TraceId> {
    owner.bytes.ok_or(OWNER_UNREADABLE)?;
    match owner.view.read()?.format {
        ViewFormat::Depth(inputs) => Ok(inputs),
        ViewFormat::Unreadable(why) => Err(why),
        ViewFormat::Color(_) => Err(trace("owner_depth_construction_path", DEPTH_INIT)),
    }
}

fn configured_view(field: &Field, binding: &Binding) -> Result<Value, TraceId> {
    let owner = binding.owner(field.slot);
    let view = if owner.address == 0 {
        None
    } else {
        owner.bytes.ok_or(OWNER_UNREADABLE)?;
        let view = owner.view.read()?.derived;
        if view.is_none() && field.name != VIEW_PARENT {
            return Err(trace("base_view_title_range", 0x9000fd));
        }
        view
    };
    let words = view.map_or([0; 8], |view| view.words);
    Ok(match field.name {
        VIEW_PARENT => Value::Address(view.map_or(0, |view| view.parent)),
        VIEW_MIPS => Value::Extent(words[4], words[5]),
        VIEW_LAYERS => Value::Extent(words[1], words[2]),
        _ => Value::U32(words[3]),
    })
}

fn samples(binding: &Binding) -> Result<Value, TraceId> {
    let mut mode = None;
    binding.each_attached(|owner| {
        let aa = owner.bytes.ok_or(OWNER_UNREADABLE)?[3];
        match mode {
            Some(seen) if seen != aa => Err(trace("attachment_aa_modes_differ", BIND)),
            _ => {
                mode = Some(aa);
                Ok(())
            }
        }
    })?;
    // The owner's anti-aliasing byte at +0x63 is read, but how the target
    // constructors turn it into a sample count is not traced.
    Err(match mode {
        Some(_) => trace("owner_aa_sample_encoding", COLOR_INIT),
        None => trace("no_bound_attachment_samples", BIND),
    })
}

fn layers(binding: &Binding) -> Result<Value, TraceId> {
    let mut derived = false;
    binding.each_attached(|owner| {
        owner.bytes.ok_or(OWNER_UNREADABLE)?;
        match owner.view.read()?.derived {
            None => Err(trace("base_view_title_range", 0x9000fd)),
            Some(_) => {
                derived = true;
                Ok(())
            }
        }
    })?;
    // `view_layers` keeps both derived words. Whether the second is the last
    // slice or a count is not traced, so no layer count is formed from them.
    Err(match derived {
        true => trace("derived_view_slice_word_semantics", RETURN_VIEW),
        false => trace("no_bound_attachment_layers", BIND),
    })
}

fn pack_load_store(load: ash::vk::AttachmentLoadOp, store: ash::vk::AttachmentStoreOp) -> u32 {
    (load.as_raw() as u32 & 0xffff) | (store.as_raw() as u32) << 16
}

// Accessors for the direct PC caller. Each takes the value one member's
// projection of the named field read, and returns `None` for any other shape.

/// `pass.attachments.area`: the rendering area covering every bound owner.
pub(in crate::gpu::native_pass) fn attachment_area(value: &Value) -> Option<ash::vk::Rect2D> {
    match *value {
        Value::Extent(width, height) if width != 0 && height != 0 => Some(ash::vk::Rect2D {
            offset: ash::vk::Offset2D { x: 0, y: 0 },
            extent: ash::vk::Extent2D { width, height },
        }),
        _ => None,
    }
}

/// `pass.attachments.color_count`: one past the last bound color slot.
pub(in crate::gpu::native_pass) fn attachment_color_count(value: &Value) -> Option<u8> {
    match *value {
        Value::U32(count) if count <= 8 => Some(count as u8),
        _ => None,
    }
}

/// `pass.attachments.load_store`: the load and store operations for every
/// attachment of the pass.
pub(in crate::gpu::native_pass) fn attachment_load_store(
    value: &Value,
) -> Option<(ash::vk::AttachmentLoadOp, ash::vk::AttachmentStoreOp)> {
    let Value::U32(packed) = *value else { return None };
    let load = ash::vk::AttachmentLoadOp::from_raw((packed & 0xffff) as i32);
    let store = ash::vk::AttachmentStoreOp::from_raw((packed >> 16) as i32);
    use ash::vk::{AttachmentLoadOp as Load, AttachmentStoreOp as Store};
    let known = matches!(load, Load::LOAD | Load::CLEAR | Load::DONT_CARE)
        && matches!(store, Store::STORE | Store::DONT_CARE);
    known.then_some((load, store))
}

/// `pass.attachments.resolve`: whether the pass resolves at its end.
pub(in crate::gpu::native_pass) fn attachment_resolve(value: &Value) -> Option<bool> {
    match *value {
        Value::Bool(resolve) => Some(resolve),
        _ => None,
    }
}

/// `pass.attachments`: the one set this reader encodes, a bind with neither a
/// depth owner nor an accepted color. Any other set refuses at the reader.
pub(in crate::gpu::native_pass) fn attachment_set_empty(value: &Value) -> bool {
    *value == EMPTY_SET
}

const EMPTY_SET: Value = Value::U32(0);

// The same decoders as methods, so the direct state reaches them through the
// reader's value type and each field is decoded only beside its encoding.
impl Value {
    pub(in crate::gpu::native_pass) fn pass_area(&self) -> Option<ash::vk::Rect2D> {
        attachment_area(self)
    }

    pub(in crate::gpu::native_pass) fn pass_color_count(&self) -> Option<u8> {
        attachment_color_count(self)
    }

    pub(in crate::gpu::native_pass) fn pass_load_store(
        &self,
    ) -> Option<(ash::vk::AttachmentLoadOp, ash::vk::AttachmentStoreOp)> {
        attachment_load_store(self)
    }

    pub(in crate::gpu::native_pass) fn pass_resolve(&self) -> Option<bool> {
        attachment_resolve(self)
    }

    pub(in crate::gpu::native_pass) fn pass_attachments_empty(&self) -> bool {
        attachment_set_empty(self)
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
        Binding::read(
            &bytes, |at| (at != 0x360).then_some([8, 0, 2, 0, 0]), |_| Some([0; 8]),
            |_| ViewAtBind::Unknown, |_| Some(None),
        )
    }

    /// A bind whose owners all read, with each owner's extent, anti-aliasing
    /// byte and view given per address. The depth owner takes `alternate`.
    fn sized(
        colors: [u64; 8], depth: u64, extent: impl Fn(u64) -> Option<(u32, u32)>, aa: impl Fn(u64) -> u8,
        view: impl Fn(u64) -> ViewAtBind, alternate: Option<Option<u32>>,
    ) -> Binding {
        let mut bytes = [0; 80];
        for (at, owner) in colors.into_iter().chain([depth]).enumerate() {
            bytes[at * 8..at * 8 + 8].copy_from_slice(&owner.to_le_bytes());
        }
        Binding::read(
            &bytes, |at| Some([28, 0, 1, aa(at - 0x60), 0]),
            |at| extent(at - 0x264).map(|(w, h)| {
                let mut out = [0; 8];
                out[..4].copy_from_slice(&w.to_le_bytes());
                out[4..].copy_from_slice(&h.to_le_bytes());
                out
            }),
            view, |_| alternate.map(|word| word.map(u32::to_le_bytes)),
        )
    }

    fn derived(layer: u32) -> ViewAtBind {
        let normalized = NormalizedView { parent: 0x900, words: [0, layer, layer, 0, 0, 1, 0, 0] };
        ViewAtBind::Read(View {
            owner: [28, 0, 1, 0, 0], format: ViewFormat::Color(primary_inputs(28, false).unwrap()),
            derived: Some(normalized),
        })
    }

    fn reason(state: FieldState<Value>) -> &'static str {
        match state {
            FieldState::Unreadable(why) => why.reason,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn area_waits_for_a_deferred_depth_extent_before_accepting_it() {
        let mut binding = sized([0; 8], 0x500, |_| Some((640, 360)), |_| 0, |_| ViewAtBind::Unknown, Some(None));
        binding.depth_alternate = FieldState::AtSubmission;
        assert_eq!(reason(leaf(AREA, None, &binding)), "alternate_depth_pending_submission");
        binding.depth_alternate = FieldState::Read(Some((640, 360)));
        assert_eq!(leaf(AREA, None, &binding), FieldState::Read(Value::Extent(640, 360)));
    }

    #[test]
    fn area_is_the_common_extent_of_every_bound_owner() {
        let same = |_| Some((1920, 1080));
        let binding = sized([0x100, 0, 0x300, 0, 0, 0, 0, 0], 0x500, same, |_| 0, |_| ViewAtBind::Unknown, Some(None));
        assert_eq!(leaf(AREA, None, &binding), FieldState::Read(Value::Extent(1920, 1080)));
        assert_eq!(attachment_area(&Value::Extent(1920, 1080)), Some(ash::vk::Rect2D {
            offset: ash::vk::Offset2D { x: 0, y: 0 }, extent: ash::vk::Extent2D { width: 1920, height: 1080 },
        }));
        // The alternate depth path agrees: (w - 1) | (h - 1) << 16.
        let packed = 1919 | 1079 << 16;
        let binding = sized([0; 8], 0x500, same, |_| 0, |_| ViewAtBind::Unknown, Some(Some(packed)));
        assert_eq!(leaf(AREA, None, &binding), FieldState::Read(Value::Extent(1920, 1080)));
        // The requested extent still comes from the first usable color alone.
        let binding = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0x500,
            |at| Some(if at == 0x100 { (640, 360) } else { (1920, 1080) }), |_| 0, |_| ViewAtBind::Unknown, Some(None));
        assert_eq!(leaf(EXTENT, None, &binding), FieldState::Read(Value::Extent(640, 360)));
    }

    #[test]
    fn area_refuses_differing_unreadable_zero_alternate_and_empty_binds() {
        let unknown = |_| ViewAtBind::Unknown;
        let binding = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0x500,
            |at| Some(if at == 0x100 { (640, 360) } else { (1920, 1080) }), |_| 0, unknown, Some(None));
        assert_eq!(reason(leaf(AREA, None, &binding)), "bound_attachment_extents_differ");
        let binding = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0x500,
            |at| (at == 0x100).then_some((640, 360)), |_| 0, unknown, Some(None));
        assert_eq!(reason(leaf(AREA, None, &binding)), "attachment_extent_unreadable");
        let binding = sized([0; 8], 0x500, |_| Some((0, 1080)), |_| 0, unknown, Some(None));
        assert_eq!(reason(leaf(AREA, None, &binding)), "zero_attachment_extent");
        let binding = sized([0; 8], 0x500, |_| Some((1920, 1080)), |_| 0, unknown, Some(Some(639 | 359 << 16)));
        assert_eq!(leaf(AREA, None, &binding), FieldState::Unreadable(
            trace("alternate_depth_extent_differs", ALTERNATE_VIEWPORT)));
        let binding = sized([0; 8], 0x500, |_| Some((1920, 1080)), |_| 0, unknown, None);
        assert_eq!(reason(leaf(AREA, None, &binding)), "alternate_depth_owner_unreadable");
        let binding = sized([0; 8], 0, |_| Some((1920, 1080)), |_| 0, unknown, None);
        assert_eq!(reason(leaf(AREA, None, &binding)), "no_bound_attachment_area");
        // An owner the setter does not select as color is not an attachment.
        let mut binding = sized([0x100, 0x200, 0, 0, 0, 0, 0, 0], 0,
            |at| Some(if at == 0x100 { (640, 360) } else { (1920, 1080) }), |_| 0, unknown, Some(None));
        binding.colors[1].bytes = Some([28, 0, 0, 0, 0]);
        assert_eq!(leaf(AREA, None, &binding), FieldState::Read(Value::Extent(640, 360)));
        binding.colors[1].bytes = None;
        assert_eq!(leaf(AREA, None, &binding), FieldState::Unreadable(OWNER_UNREADABLE));
        assert_eq!(attachment_area(&Value::Extent(0, 4)), None);
        assert_eq!(attachment_area(&Value::U32(4)), None);
    }

    #[test]
    fn color_count_load_store_and_resolve_follow_the_bound_set() {
        let unknown = |_| ViewAtBind::Unknown;
        let binding = sized([0x100, 0, 0x300, 0, 0, 0, 0, 0], 0x500, |_| Some((64, 64)), |_| 0, unknown, Some(None));
        assert_eq!(leaf(COLOR_COUNT, None, &binding), FieldState::Read(Value::U32(3)));
        let value = match leaf(LOAD_STORE, None, &binding) {
            FieldState::Read(value) => value,
            other => panic!("{other:?}"),
        };
        assert_eq!(attachment_load_store(&value), Some((
            ash::vk::AttachmentLoadOp::LOAD, ash::vk::AttachmentStoreOp::STORE)));
        assert_eq!(leaf(RESOLVE, None, &binding), FieldState::Read(Value::Bool(false)));
        assert_eq!(attachment_color_count(&Value::U32(3)), Some(3));
        assert_eq!(attachment_resolve(&Value::Bool(false)), Some(false));
        let depth_only = sized([0; 8], 0x500, |_| Some((64, 64)), |_| 0, unknown, Some(None));
        assert_eq!(leaf(COLOR_COUNT, None, &depth_only), FieldState::Read(Value::U32(0)));
        // An unreadable color owner leaves the attachment set, and every
        // choice that depends on it, unread.
        let mut binding = binding;
        binding.colors[2].bytes = None;
        for name in [COLOR_COUNT, LOAD_STORE, RESOLVE] {
            assert_eq!(leaf(name, None, &binding), FieldState::Unreadable(OWNER_UNREADABLE), "{name}");
        }
        assert_eq!(attachment_color_count(&Value::U32(9)), None);
        assert_eq!(attachment_load_store(&Value::U32(7)), None);
        assert_eq!(attachment_load_store(&Value::Bool(false)), None);
        assert_eq!(attachment_resolve(&Value::U32(0)), None);
    }

    #[test]
    fn samples_and_layers_stay_unread_by_name() {
        let binding = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0, |_| Some((64, 64)), |_| 0, |_| derived(3), Some(None));
        assert_eq!(leaf(SAMPLES, None, &binding), FieldState::Unreadable(trace("owner_aa_sample_encoding", COLOR_INIT)));
        assert_eq!(leaf(LAYERS, None, &binding), FieldState::Unreadable(
            trace("derived_view_slice_word_semantics", RETURN_VIEW)));
        let binding = sized([0x100, 0x200, 0, 0, 0, 0, 0, 0], 0, |_| Some((64, 64)), |at| (at == 0x200) as u8,
            |_| ViewAtBind::Unknown, Some(None));
        assert_eq!(reason(leaf(SAMPLES, None, &binding)), "attachment_aa_modes_differ");
        assert_eq!(leaf(LAYERS, None, &binding), FieldState::Unreadable(trace("unknown_since_enable", DERIVE)));
        let base = |_| ViewAtBind::Read(View {
            owner: [28, 0, 1, 0, 0], format: ViewFormat::Color(primary_inputs(28, false).unwrap()), derived: None,
        });
        let binding = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0, |_| Some((64, 64)), |_| 0, base, Some(None));
        assert_eq!(reason(leaf(LAYERS, None, &binding)), "base_view_title_range");
        let empty = sized([0; 8], 0, |_| None, |_| 0, |_| ViewAtBind::Unknown, None);
        assert_eq!(reason(leaf(SAMPLES, None, &empty)), "no_bound_attachment_samples");
        assert_eq!(reason(leaf(LAYERS, None, &empty)), "no_bound_attachment_layers");
    }

    #[test]
    fn only_a_bind_with_no_depth_and_no_color_reads_as_the_empty_attachment_set() {
        let unknown = |_| ViewAtBind::Unknown;
        let empty = sized([0; 8], 0, |_| Some((64, 64)), |_| 0, unknown, Some(None));
        let value = match leaf(ATTACHMENTS, None, &empty) {
            FieldState::Read(value) => value,
            other => panic!("{other:?}"),
        };
        assert!(value.pass_attachments_empty());
        // A bound color or depth owner is a set this reader cannot name views for.
        let color = sized([0x100, 0, 0, 0, 0, 0, 0, 0], 0, |_| Some((64, 64)), |_| 0, unknown, Some(None));
        assert_eq!(reason(leaf(ATTACHMENTS, None, &color)), "reaching_color_write_and_export_masks");
        let depth = sized([0; 8], 0x500, |_| Some((64, 64)), |_| 0, unknown, Some(None));
        assert_eq!(reason(leaf(ATTACHMENTS, None, &depth)), "reaching_effective_attachments");
        for other in [Value::U32(1), Value::Formats([None; 8]), Value::Address(0), Value::Bool(false)] {
            assert!(!other.pass_attachments_empty(), "{other:?}");
        }
        // The methods the direct state calls are the free decoders.
        let area = Value::Extent(64, 32);
        assert_eq!(area.pass_area(), attachment_area(&area));
        assert_eq!(Value::U32(8).pass_color_count(), Some(8));
        assert_eq!(Value::U32(9).pass_color_count(), None);
        let clear = Value::U32(pack_load_store(ash::vk::AttachmentLoadOp::CLEAR, ash::vk::AttachmentStoreOp::DONT_CARE));
        assert_eq!(clear.pass_load_store(), Some((ash::vk::AttachmentLoadOp::CLEAR, ash::vk::AttachmentStoreOp::DONT_CARE)));
        assert_eq!(Value::Bool(true).pass_resolve(), Some(true));
        assert_eq!(Value::U32(1).pass_resolve(), None);
    }

    #[test]
    fn every_pass_field_the_typed_state_names_is_a_pass_reader_field() {
        for name in [AREA, SAMPLES, LOAD_STORE, LAYERS, RESOLVE, COLOR_COUNT, ATTACHMENTS, CONFIGURED] {
            assert!(FIELDS.iter().any(|field| field.name == name), "{name}");
        }
        for (i, a) in FIELDS.iter().enumerate() {
            assert!(FIELDS[..i].iter().all(|b| (a.name, a.slot) != (b.name, b.slot)), "{}", a.name);
        }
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
            assert_eq!(state.reaching(0x10, 0x2dd30 + 0x28 * u64::from(index)), FieldState::Read(&binding));
            assert!(matches!(state.reaching(0x20, pass.descriptor.unwrap()), FieldState::Unreadable(_)));
            assert_eq!(leaf(COLOR_FORMATS, None, &binding), FieldState::Read(Value::Formats([None; 8])));
            assert_eq!(leaf(DEPTH_FORMAT, None, &binding), FieldState::Read(Value::Format(Some(8))));
            assert_eq!(leaf(EFFECTIVE_COLORS, None, &binding), FieldState::Read(Value::Formats([None; 8])));
        }
    }

    #[test]
    fn one_bind_reaches_two_walks_and_later_bind_keeps_the_earlier_copy() {
        let binding = bound([0; 8], 0x100, 0);
        let pass = Pass::new(0x10, 0x50, 0, Some(0x1000));
        let mut state = State { binding: FieldState::Read(binding), pass: Some(pass) };
        let first = state;
        assert_eq!(state.reaching(0x10, 0x2dd30), FieldState::Read(&binding));
        state.pass = Some(Pass::new(0x10, 0x60, 1, Some(0x1000)));
        let second = state;
        state.bind(FieldState::Read(bound([0; 8], 0x200, 0)));
        assert_eq!(first.reaching(0x10, 0x2dd30), FieldState::Read(&binding));
        assert_eq!(second.reaching(0x10, 0x2dd58), FieldState::Read(&binding));
        assert_ne!(state.reaching(0x10, 0x2dd58), second.reaching(0x10, 0x2dd58));
    }

    #[test]
    fn holes_null_depth_failed_owner_and_duplicate_addresses_are_distinct() {
        let binding = bound([0x100, 0, 0x100, 0x300, 0, 0, 0, 0], 0, 0xdead_0000);
        assert_eq!(leaf(CONFIGURED, Some(2), &binding), FieldState::Read(Value::Address(0x100)));
        assert_eq!(leaf(CONFIGURED, Some(1), &binding), FieldState::Read(Value::Address(0)));
        assert_eq!(leaf(OWNER_BYTES, Some(3), &binding), FieldState::Unreadable(OWNER_UNREADABLE));
        assert_eq!(leaf(COLOR_FORMATS, None, &binding), FieldState::Unreadable(OWNER_UNREADABLE));
        assert_eq!(leaf(DEPTH_FORMAT, None, &binding), FieldState::Read(Value::Format(None)));
        assert_eq!(leaf(EFFECTIVE_DEPTH, None, &binding), FieldState::Read(Value::Format(None)));
        assert_eq!(leaf(FLAGS, None, &binding), FieldState::Read(Value::U32(0xdead_0000)));
    }

    #[test]
    fn owner_format_enum_maps_layout_number_and_swap_independently() {
        use ash::vk::Format;
        assert_eq!(primary_inputs(0, false), Ok(ColorInputs::new(10, 0, Some(0))));
        assert_eq!(primary_inputs(0, true), Ok(ColorInputs::new(10, 6, Some(0))));
        assert_eq!(primary_inputs(0, true).unwrap().format(), Ok(Format::R8G8B8A8_SRGB.as_raw()));
        assert_eq!(primary_inputs(26, false).unwrap().format(), Ok(Format::A2R10G10B10_UNORM_PACK32.as_raw()));
        assert_eq!(primary_inputs(28, false).unwrap().number_class(), 2);
        assert_eq!(primary_inputs(7, false).unwrap().swap(), Err(trace("owner_swizzle_not_color_swap", 0x1d1d4e0)));
        assert_eq!(primary_inputs(11, false).unwrap().format(), Err(trace("owner_color_selector_not_in_a5", 0x8ffb0d)));
        assert!(primary_inputs(30, false).is_err());
    }

    #[test]
    fn two_derived_views_share_a_parent_but_keep_their_own_ranges_and_lifetimes() {
        let book = ViewBook::new();
        let parent = 0x100;
        let owner = [8, 0, 2, 0, 0];
        let depth = ViewFormat::Depth(DepthInputs { z: 3, stencil: false });
        book.publish(parent, 1, 2, View { owner, format: depth, derived: None }).unwrap();
        let make = |layer| {
            let normalized = NormalizedView { parent, words: [2, layer, layer, 0, 0, 1, 0, 8] };
            View { owner, format: normalized.format(depth), derived: Some(normalized) }
        };
        book.publish(0x200, 1, 2, make(3)).unwrap();
        book.publish(0x300, 1, 2, make(4)).unwrap();
        let mut binding = bound([0; 8], 0x200, 0);
        binding.depth.view = book.bound(0x200, 1, 2);
        assert_eq!(leaf(VIEW_PARENT, None, &binding), FieldState::Read(Value::Address(parent)));
        assert_eq!(leaf(VIEW_LAYERS, None, &binding), FieldState::Read(Value::Extent(3, 3)));
        assert_eq!(leaf(CONFIGURED_DEPTH_FORMAT, None, &binding), FieldState::Read(
            Value::Format(Some(ash::vk::Format::D32_SFLOAT.as_raw()))));
        let frozen = binding;
        book.retire(0x200, 1, 2).unwrap();
        binding.depth.view = book.bound(0x200, 1, 2);
        assert_eq!(leaf(VIEW_LAYERS, None, &binding), FieldState::Unreadable(trace("attachment_view_retired", RETIRE)));
        assert_eq!(leaf(VIEW_LAYERS, None, &frozen), FieldState::Read(Value::Extent(3, 3)));
        assert_eq!(book.bound(0x300, 1, 2), ViewAtBind::Read(make(4)));
        assert_eq!(book.bound(0x300, 2, 2), ViewAtBind::Unknown);
        book.publish(0x200, 1, 2, make(5)).unwrap();
        assert_eq!(book.bound(0x200, 1, 2), ViewAtBind::Read(make(5)));
        assert_eq!(book.bound(0x200, 1, 2).verify_owner([9, 0, 2, 0, 0]), ViewAtBind::Unreadable(
            trace("attachment_owner_republished", BIND)));
    }

    #[test]
    fn a_primary_replacement_clears_only_a_reaching_tombstone() {
        let views = ViewBook::new();
        let targets = ViewBook::with_pending(0);
        let address = 0x1230;
        let view = View {
            owner: [0; 5], format: ViewFormat::Depth(DepthInputs { z: 1, stencil: false }), derived: None,
        };
        views.retire(address, 7, 9).unwrap();
        assert_eq!(views.publish_replacement(address, 7, || Err(Loss::Full)), Err(Loss::Full));
        assert_eq!(views.lookup(address, 7, 9), Err(trace("attachment_view_retired", RETIRE)));
        views.publish_replacement(address, 7, || targets.publish(address, 7, 9, view)).unwrap();
        assert_eq!(views.lookup(address, 7, 9), Ok(None));
        assert_eq!(targets.lookup(address, 7, 9).unwrap().unwrap().1, view);

        views.publish(address, 7, 9, view).unwrap();
        views.publish_replacement(address, 7, || targets.publish(address, 7, 9, view)).unwrap();
        assert_eq!(views.lookup(address, 7, 9).unwrap().unwrap().1, view);
    }

    #[test]
    fn duplicate_configured_colors_wait_for_effective_view_proof() {
        let mut binding = bound([0x100, 0, 0x100, 0, 0, 0, 0, 0], 0, 0);
        for slot in [0, 2] {
            let owner = &mut binding.colors[slot];
            owner.bytes = Some([28, 0, 1, 0, 0]);
            owner.view = ViewAtBind::Read(View {
                owner: owner.bytes.unwrap(),
                format: ViewFormat::Color(primary_inputs(28, false).unwrap()),
                derived: None,
            });
        }
        assert_eq!(leaf(COLOR_NUMBER_CLASS, Some(2), &binding), FieldState::Read(Value::U32(2)));
        assert_eq!(leaf(EFFECTIVE_COLORS, None, &binding), FieldState::Unreadable(
            trace("duplicate_effective_view_identity", RETURN_VIEW)));
    }
}
