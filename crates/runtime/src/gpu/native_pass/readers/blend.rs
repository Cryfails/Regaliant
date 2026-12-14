//! Class 1 blend state from the title's semantic constructors and setters.
use std::cell::UnsafeCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};

use super::super::{game::TraceId, span, tables};
use super::sites::{self, Abi, Fingerprint, HookArgs, REGISTRATION_GENERATION};
use super::types::{Capture, CaptureFailure, Field, FieldState, FrozenMember, LowerLeaf, ReaderSite, Source, Value};
use super::Loss;

const SHARED: u64 = 0x902000;
const SEPARATE: u64 = 0x901f87;
const FIVE: u64 = 0x902090;
const PRESETS_DONE: u64 = 0x904ac8;
const MATERIAL_LOAD: u64 = 0xa83953;
const MATERIAL_UPDATE: u64 = 0xa86023;
const LOAD_DONE: u64 = 0xa83971;
const UPDATE_DONE: u64 = 0xa86044;
const BROADCAST_SET: u64 = 0x9113a0;
const FIVE_SET: u64 = 0x9116d0;
const MATERIAL_RECORD: u64 = 0x4b8;
const RENDERER_PTR: u64 = 0x2f0a5f8;

const fn fingerprint(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

const fn site(
    rva: u64, len: usize, hash: u64,
    handler: fn(&HookArgs<'_>, &Capture<State>) -> Result<(), CaptureFailure>,
) -> ReaderSite<State> {
    ReaderSite {
        code: fingerprint(rva, len, hash),
        abi: Abi { xmm: 0, prologue_stack_bytes: 0 },
        handler,
    }
}

pub(super) static SITES: &[ReaderSite<State>] = &[
    site(SHARED, 6, 0x08ea367bb050ce66c, construct),
    site(SEPARATE, 7, 0x3fa0b9c758b0e86c, construct),
    site(FIVE, 5, 0xa554a23dbce8a863, construct),
    site(PRESETS_DONE, 8, 0xa8c1a94330637da2, publish_presets),
    site(MATERIAL_LOAD, 6, 0xdce2f3c275c4ff39, stage_material),
    site(MATERIAL_UPDATE, 7, 0x6625188c0c8a7271, stage_material),
    site(LOAD_DONE, 8, 0xf453c33716d9d969, publish_material),
    site(UPDATE_DONE, 7, 0x69d1f71f01cbbd55, publish_material),
    site(BROADCAST_SET, 6, 0x082d75a35aabe38aa, apply_setter),
    site(FIVE_SET, 6, 0x082d75a35aabe38aa, apply_setter),
];

pub(super) static CALLERS: &[Fingerprint] = &[
    // Calls and stores that carry the returned recipes to renderer records.
    fingerprint(0x9047ce, 56, 0xf4db5accd411c7cd),
    fingerprint(0x90481f, 16, 0xdd372bd981a921fb),
    fingerprint(0x90484e, 22, 0xbb5408847cce590c),
    fingerprint(0x904879, 361, 0x95bd92a265eae2ce),
    fingerprint(0x904a19, 175, 0xa3f3dacb524696cf),
    // Both material publishers, the selector and its jump table.
    fingerprint(0xa83931, 72, 0x38c7abe8a2234553),
    fingerprint(0xa86010, 59, 0xf7a577ea518e541c),
    fingerprint(0xa843d0, 219, 0x944adaa98e7ce463),
    fingerprint(0x25106e8, 32, 0x04764fafbdaec3cd),
    fingerprint(0xa84de0, 203, 0x887e173038f30c25),
    fingerprint(0x91165a, 4, 0xe115316e27202d97),
    fingerprint(0x911846, 4, 0xe115516e272063f7),
    // Verify the constructor rules used to interpret the arguments.
    fingerprint(SHARED, 136, 0xb60beebe19c20ad8),
    fingerprint(SEPARATE, 106, 0x7bd52f7be4c1cff8),
    fingerprint(FIVE, 701, 0xc8e3cbba84181b77),
];

pub(super) fn install() {
    PRESETS.get_or_init(Receipts::new);
    MATERIALS.get_or_init(Receipts::new);
}

pub(super) fn capture(
    site: &ReaderSite<State>, args: &HookArgs<'_>, capture: &Capture<State>,
) -> Result<(), CaptureFailure> {
    (site.handler)(args, capture).map_err(|failure| {
        if failure.state_invalidated {
            return failure;
        }
        // Constructor and publication failures invalidate object receipts.
        // They cannot change encoder state that a setter already copied.
        if matches!(failure.reason, Loss::Generation | Loss::Mapping | Loss::MissedObservation) {
            match args.site {
                MATERIAL_LOAD | MATERIAL_UPDATE | LOAD_DONE | UPDATE_DONE => materials().invalidate(),
                PRESETS_DONE => presets().invalidate(),
                _ => {
                    presets().invalidate();
                    materials().invalidate();
                }
            }
        }
        CaptureFailure { state_invalidated: true, ..failure }
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Equation {
    op: u8,
    src: u8,
    dst: u8,
}

impl Equation {
    fn new(op: u32, src: u32, dst: u32) -> Result<Self, Gap> {
        if op & !0xe0 != 0 || src > 31 || dst > 31 {
            return Err(Gap::SelectorEncoding);
        }
        Ok(Self { op: (op >> 5) as u8, src: src as u8, dst: dst as u8 })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Control {
    enabled: bool,
    rgb: Equation,
    alpha: Equation,
}

impl Control {
    /// The slot's CB_BLENDn_CONTROL fields (Mesa register database, gfx10): COLOR_SRCBLEND 4:0, COLOR_COMB_FCN 7:5,
    /// COLOR_DESTBLEND 12:8, ALPHA_SRCBLEND 20:16, ALPHA_COMB_FCN 23:21, ALPHA_DESTBLEND 28:24, SEPARATE_ALPHA_BLEND 29 and
    /// ENABLE 30. The title's selectors are already in these field encodings (`Equation::new` takes the combine function at
    /// bits 7:5), so each field holds its selector unchanged and the word decodes back to exactly this control. The alpha
    /// fields always hold the alpha selectors; SEPARATE is set only where they differ from the colour ones, and either value
    /// decodes to the same equation where they agree. DISABLE_ROP3 (bit 31) has no title source and is not carried.
    fn word(self) -> u32 {
        let fields = |e: Equation| u32::from(e.src) | (u32::from(e.op) << 5) | (u32::from(e.dst) << 8);
        fields(self.rgb) | (fields(self.alpha) << 16) | (u32::from(self.alpha != self.rgb) << 29) | (u32::from(self.enabled) << 30)
    }
}

type SlotControl = Result<Control, Gap>;

fn control(rgb: [u32; 3], alpha: [u32; 3], force_enable: bool) -> SlotControl {
    Ok(Control {
        enabled: force_enable || rgb != [0, 1, 0],
        rgb: Equation::new(rgb[0], rgb[1], rgb[2])?,
        alpha: Equation::new(alpha[0], alpha[1], alpha[2])?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gap {
    BeforeCapture,
    Publication,
    Invalidated,
    Remapped,
    Publisher,
    SelectorRead,
    SelectorEncoding,
    ConstructorArgs,
    ConstructorDestination,
    SetterSource,
    SetterMask,
    MissingTail,
}

impl Gap {
    fn trace(self, rva: u32) -> TraceId {
        let reason = match self {
            Self::BeforeCapture => "unknown_since_enable",
            Self::Publication => "blend_publication_incomplete",
            Self::Invalidated => "blend_receipt_lost",
            Self::Remapped => "blend_receipt_mapping_lifetime",
            Self::Publisher => "blend_publisher_order_unproved",
            Self::SelectorRead => "material_blend_selectors_unreadable",
            Self::SelectorEncoding => "blend_constructor_selector_encoding",
            Self::ConstructorArgs => "blend_constructor_arguments_unreadable",
            Self::ConstructorDestination => "blend_constructor_destination_unproved",
            Self::SetterSource => "blend_setter_source_mismatch",
            Self::SetterMask => "blend_setter_mask_unreadable_or_changed",
            Self::MissingTail => "blend_tail_no_reaching_writer",
        };
        TraceId { reason, next_rva: rva }
    }
}

#[derive(Clone, Copy, Debug)]
struct Recipe {
    rows: [SlotControl; 5],
    mask: u32,
    five: bool,
}

impl Recipe {
    fn broadcast(row: SlotControl, mask: u32) -> Self {
        Self { rows: [row; 5], mask, five: false }
    }

    fn five(count: u32, bytes: &[u8], mask: u32) -> Result<Self, Gap> {
        let count = count as usize;
        if !(1..=5).contains(&count) || bytes.len() != count * 24 {
            return Err(Gap::ConstructorArgs);
        }
        // The title repeats its last input when there are fewer than five rows.
        let rows = std::array::from_fn(|slot| {
            let start = slot.min(count - 1) * 24;
            let word = |offset| dword(bytes, start + offset);
            control([word(0), word(4), word(8)], [word(12), word(16), word(20)], false)
        });
        Ok(Self { rows, mask, five: true })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Selectors {
    kind: u32,
    blend: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Branch {
    Technique10,
    Preset,
    Five,
    Material,
    DirectSetter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Selection {
    address: u64,
    material: Option<u64>,
    technique: Option<i32>,
    selectors: Option<Selectors>,
    branch: Branch,
    publication: Option<u64>,
    five: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) struct State {
    slots: [SlotControl; 8],
    mask: Option<u32>,
    selection: Option<Selection>,
}

super::state::version_fields!(
    slots: [SlotControl; 8],
    mask: Option<u32>,
    selection: Option<Selection>,
);

impl Default for State {
    fn default() -> Self {
        Self { slots: [Err(Gap::MissingTail); 8], mask: None, selection: None }
    }
}

impl State {
    fn apply(&mut self, five: bool, recipe: Result<Recipe, Gap>, mask: Option<u32>, selection: Selection) {
        let rows = recipe.and_then(|recipe| {
            if recipe.five != five {
                return Err(Gap::SetterSource);
            }
            if Some(recipe.mask) != mask {
                return Err(Gap::SetterMask);
            }
            Ok(recipe.rows)
        });
        if five {
            self.slots[..5].copy_from_slice(&rows.unwrap_or_else(|why| [Err(why); 5]));
        } else {
            self.slots.fill(rows.map_or_else(Err, |rows| rows[0]));
        }
        self.mask = mask;
        self.selection = Some(selection);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    epoch: u64,
    mapping: u64,
    producer: u64,
}

impl Stamp {
    fn capture(args: &HookArgs<'_>, mapping: u64) -> Self {
        Self {
            epoch: args.epoch,
            mapping,
            producer: span::producer().unwrap_or_default(),
        }
    }
}

#[derive(Clone, Copy)]
enum Phase {
    Preset { renderer: u64 },
    Material {
        frame: u64,
        selectors: Option<Selectors>,
        separate_mask: Option<u32>,
        source: Option<(u64, u64)>,
    },
    Published { selectors: Option<Selectors> },
    Conflict,
}

#[derive(Clone, Copy)]
struct Receipt {
    stamp: Stamp,
    address: u64,
    generation: u64,
    loss: u64,
    recipe: Result<Recipe, Gap>,
    phase: Phase,
}

struct ReceiptSlot {
    busy: AtomicBool,
    entry: UnsafeCell<Option<Receipt>>,
}

// A successful claim excludes both readers and writers. The payload is Copy
// and never escapes by reference. A contending title thread returns immediately.
unsafe impl Sync for ReceiptSlot {}

impl ReceiptSlot {
    const fn new() -> Self {
        Self { busy: AtomicBool::new(false), entry: UnsafeCell::new(None) }
    }

    fn access<T>(&self, run: impl FnOnce(&mut Option<Receipt>) -> T) -> Option<T> {
        if self.busy.compare_exchange(false, true, Acquire, Relaxed).is_err() {
            return None;
        }
        struct ReleaseSlot<'a>(&'a AtomicBool);
        impl Drop for ReleaseSlot<'_> {
            fn drop(&mut self) {
                self.0.store(false, Release);
            }
        }
        let _release = ReleaseSlot(&self.busy);
        Some(run(unsafe { &mut *self.entry.get() }))
    }
}

struct Receipts<const N: usize> {
    slots: Box<[ReceiptSlot]>,
    occupied: AtomicU64,
    generation: AtomicU64,
    loss: AtomicU64,
}

impl<const N: usize> Receipts<N> {
    fn new() -> Self {
        Self {
            slots: (0..N).map(|_| ReceiptSlot::new()).collect(),
            occupied: AtomicU64::new(0),
            generation: AtomicU64::new(1),
            loss: AtomicU64::new(0),
        }
    }

    fn slot(&self, address: u64) -> &ReceiptSlot {
        let key = (address >> 2).wrapping_mul(0x9e3779b97f4a7c15);
        &self.slots[(key >> (64 - N.ilog2())) as usize]
    }

    fn invalidate(&self) {
        self.loss.fetch_add(1, AcqRel);
    }

    fn edit<T>(&self, address: u64, run: impl FnOnce(&mut Option<Receipt>) -> Result<T, Loss>) -> Result<T, Loss> {
        self.slot(address).access(run).unwrap_or_else(|| {
            // A missed write could leave an older receipt at this address.
            self.invalidate();
            Err(Loss::Busy)
        })
    }

    fn stage(
        &self, address: u64, stamp: Stamp, recipe: Result<Recipe, Gap>, phase: Phase,
        inserted: impl FnOnce(bool),
    ) -> Result<(), Loss> {
        self.edit(address, |slot| {
            let loss = self.loss.load(Acquire);
            if let Some(old) = slot {
                if old.stamp.epoch > stamp.epoch || old.stamp.mapping > stamp.mapping {
                    return Err(Loss::Generation);
                }
                if old.stamp.epoch == stamp.epoch && old.stamp.mapping == stamp.mapping {
                    if old.address != address && old.loss == loss {
                        return Err(Loss::Full);
                    }
                    if old.address == address
                        && (old.stamp.producer != stamp.producer || matches!(old.phase, Phase::Conflict))
                    {
                        old.phase = Phase::Conflict;
                        return Err(Loss::Writer);
                    }
                }
            }
            if slot.is_none() { self.occupied.fetch_add(1, Relaxed); }
            inserted(slot.is_none());
            let generation = self.generation.fetch_add(1, Relaxed);
            *slot = Some(Receipt { stamp, address, generation, loss, recipe, phase });
            Ok(())
        })
    }

    fn pending(&self, address: u64, stamp: Stamp, run: impl FnOnce(&mut Receipt) -> Result<(), Loss>) -> Result<(), Loss> {
        self.edit(address, |slot| {
            let entry = slot.as_mut().filter(|entry| {
                entry.address == address && entry.stamp == stamp && stamp.producer != 0
                    && entry.loss == self.loss.load(Acquire)
            }).ok_or(Loss::Generation)?;
            run(entry)
        })
    }

    fn read(&self, address: u64, stamp: Stamp, selectors: Option<Selectors>) -> Result<(u64, Result<Recipe, Gap>), Gap> {
        self.slot(address).access(|slot| {
            let entry = slot.as_ref().filter(|entry| {
                entry.address == address
            }).ok_or(Gap::BeforeCapture)?;
            let registered = entry.stamp.epoch == REGISTRATION_GENERATION;
            let key = super::types::ReceiptKey { generation: entry.stamp.epoch, mapping: entry.stamp.mapping };
            if !key.reaches(stamp.epoch) {
                if registered { sites::registration_stale(); }
                return Err(Gap::BeforeCapture);
            }
            if entry.stamp.mapping != stamp.mapping {
                if registered {
                    sites::registration_remap();
                    return Err(Gap::Remapped);
                }
                return Err(Gap::Invalidated);
            }
            if entry.loss != self.loss.load(Acquire) {
                if registered { sites::registration_stale(); }
                return Err(Gap::Invalidated);
            }
            if entry.stamp.producer != stamp.producer || stamp.producer == 0 {
                return Err(Gap::Publisher);
            }
            match entry.phase {
                Phase::Published { selectors: published } if published == selectors => Ok((entry.generation, entry.recipe)),
                Phase::Published { .. } => Err(Gap::SetterSource),
                Phase::Conflict => Err(Gap::Publisher),
                _ => Err(Gap::Publication),
            }
        }).unwrap_or(Err(Gap::Invalidated))
    }
}

const PRESET_SLOTS: usize = 128;
const MATERIAL_SLOTS: usize = 4096;
pub(super) const REGISTRATION_CAPACITY: usize = PRESET_SLOTS + MATERIAL_SLOTS;
static PRESETS: OnceLock<Receipts<PRESET_SLOTS>> = OnceLock::new();
static MATERIALS: OnceLock<Receipts<MATERIAL_SLOTS>> = OnceLock::new();

pub(super) fn memory_usage() -> super::super::memory::Usage {
    fn usage<const N: usize>(book: Option<&Receipts<N>>) -> super::super::memory::Usage {
        book.map_or_else(Default::default, |book|
            super::super::memory::Usage::new(book.occupied.load(Relaxed) as usize, size_of_val(&*book.slots)))
    }
    [usage(PRESETS.get()), usage(MATERIALS.get())].into_iter().sum()
}

fn presets() -> &'static Receipts<PRESET_SLOTS> {
    PRESETS.get().expect("blend preset receipts installed")
}

fn materials() -> &'static Receipts<MATERIAL_SLOTS> {
    MATERIALS.get().expect("blend material receipts installed")
}

fn dword(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn read_at<const N: usize>(capture: &Capture<State>, base: u64, offset: u64) -> Option<[u8; N]> {
    if base == 0 {
        return None;
    }
    capture.read(base.checked_add(offset)?)
}

fn return_rva(capture: &Capture<State>, rsp: u64, offset: u64) -> Option<u64> {
    let base = crate::jobidle::image_base();
    let address = u64::from_le_bytes(read_at(capture, rsp, offset)?);
    address.checked_sub(base).filter(|_| base != 0)
}

// Return PCs from the fingerprinted constructor callers. RBX remains the
// renderer through the direct stores and the two stack-to-renderer copies.
static PRESET_RETURNS: &[(u64, u64, u64)] = &[
    (0x9047d3, 0x28, SHARED),
    (0x9047fb, 0x40, SEPARATE),
    (0x904824, 0x58, SEPARATE),
    (0x904853, 0xac, SEPARATE),
    (0x90487e, 0x64, SHARED),
    (0x90489c, 0x34, SHARED),
    (0x9048bd, 0x4c, SHARED),
    (0x9048de, 0x70, SHARED),
    (0x9048ff, 0x7c, SHARED),
    (0x904920, 0x88, SHARED),
    (0x904947, 0x94, SHARED),
    (0x904971, 0xa0, SHARED),
    (0x90499b, 0xb8, SHARED),
    (0x9049c5, 0xc4, SHARED),
    (0x904a1e, 0xd0, FIVE),
    (0x904a9f, 0xfc, FIVE),
];

fn constructor_args(args: &HookArgs<'_>, capture: &Capture<State>, rsp: u64) -> Result<Recipe, Gap> {
    let word = |reg| args.gpr(reg) as u32;
    let rgb = [word(6), word(2), word(1)];
    match args.site {
        SHARED => Ok(Recipe::broadcast(control(rgb, rgb, false), word(8))),
        SEPARATE => {
            let stack = read_at::<12>(capture, rsp, 8).ok_or(Gap::ConstructorArgs)?;
            let alpha = [word(8), word(9), dword(&stack, 0)];
            Ok(Recipe::broadcast(control(rgb, alpha, true), dword(&stack, 8)))
        }
        FIVE => {
            let len = (word(1) as usize).checked_mul(24).ok_or(Gap::ConstructorArgs)?;
            let mut bytes = [0; 120];
            let rows = bytes.get_mut(..len).filter(|rows| !rows.is_empty()).ok_or(Gap::ConstructorArgs)?;
            capture.copy(args.gpr(2), rows).ok_or(Gap::ConstructorArgs)?;
            Recipe::five(word(1), rows, word(8))
        }
        _ => Err(Gap::ConstructorArgs),
    }
}

fn construct(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let stamp = Stamp::capture(args, capture.mapping());
    let rsp = args.entry_rsp().ok_or(Loss::Mapping)?;
    let caller = return_rva(capture, rsp, 0).ok_or(Loss::Mapping)?;
    let recipe = constructor_args(args, capture, rsp);
    if args.site == SEPARATE && caller == 0xa8445d {
        // a843d0 pushes RBP and two stack arguments before calling 901f80.
        let material = match return_rva(capture, rsp, 0x20) {
            Some(0xa83964) => args.gpr(3),
            Some(0xa86036) => args.gpr(13),
            _ => return Err(Loss::MissedObservation.into()),
        };
        let address = material.checked_add(MATERIAL_RECORD).ok_or(Loss::Mapping)?;
        materials().pending(address, stamp, |entry| {
            let Phase::Material { separate_mask: Some(expected), .. } = entry.phase else {
                return Err(Loss::Generation);
            };
            entry.recipe = recipe.and_then(|recipe| {
                if recipe.mask == expected { Ok(recipe) } else { Err(Gap::ConstructorArgs) }
            });
            Ok(())
        })?;
    } else if let Some(&(_, offset, _)) = PRESET_RETURNS.iter()
        .find(|&&(pc, _, site)| pc == caller && site == args.site)
    {
        let renderer = args.gpr(3);
        let address = renderer.checked_add(offset).ok_or(Loss::Mapping)?;
        let recipe = if args.site == FIVE && args.gpr(7) != args.gpr(5).wrapping_sub(0xce0) {
            Err(Gap::ConstructorDestination)
        } else {
            recipe
        };
        presets().stage(address, stamp, recipe, Phase::Preset { renderer }, |added| args.registered(1, added))?;
    }
    Ok(())
}

fn publish_presets(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let stamp = Stamp::capture(args, capture.mapping());
    let renderer = args.gpr(3);
    let mut result = Ok(());
    for &(_, offset, _) in PRESET_RETURNS {
        let address = renderer.checked_add(offset).ok_or(Loss::Mapping)?;
        let publish = presets().pending(address, stamp, |entry| {
            if matches!(entry.phase, Phase::Preset { renderer: owner } if owner == renderer) {
                entry.phase = Phase::Published { selectors: None };
                args.registered(1, false);
                Ok(())
            } else {
                Err(Loss::Generation)
            }
        });
        result = result.and(publish);
    }
    result.map_err(Into::into)
}

fn selectors(capture: &Capture<State>, material: u64) -> Option<Selectors> {
    let words = read_at::<16>(capture, material, 0x3d8)?;
    Some(Selectors { kind: dword(&words, 0), blend: dword(&words, 12) })
}

fn preset(kind: Selectors, flags: u32) -> Option<u64> {
    Some(match kind.blend {
        1 if kind.kind == 6 => 0x7c,
        1 | 3 | 7 => 0x40,
        2 => 0x58,
        4 => 0xa0,
        5 => 0x88,
        6 if flags & 0x40 == 0 => return None,
        6 => 0x40,
        _ => 0x28,
    })
}

fn stage_material(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let stamp = Stamp::capture(args, capture.mapping());
    let load = args.site == MATERIAL_LOAD;
    let material = args.gpr(if load { 3 } else { 13 });
    let frame = args.gpr(5);
    let address = material.checked_add(MATERIAL_RECORD).ok_or(Loss::Mapping)?;
    let kind = if load {
        Some(args.gpr(7) as u32)
    } else {
        read_at(capture, material, 0x3d8).map(u32::from_le_bytes)
    };
    let selectors = kind.map(|kind| Selectors { kind, blend: args.gpr(6) as u32 });
    let flags = read_at(capture, material, 0x3f0).map(u32::from_le_bytes);
    let incoming_mask = if load {
        frame.checked_sub(0x120).and_then(|address| capture.read(address)).map(u32::from_le_bytes)
    } else {
        Some(args.gpr(2) as u32)
    };
    let mut separate_mask = None;
    let mut source = None;
    let recipe = (|| {
        let kind = selectors.ok_or(Gap::SelectorRead)?;
        let flags = flags.ok_or(Gap::SelectorRead)?;
        let mask = incoming_mask.ok_or(Gap::ConstructorArgs)?;
        let Some(offset) = preset(kind, flags) else {
            // Kind 6 obtains its equation and resulting mask at 901f87.
            separate_mask = Some(if kind.kind == 1 { 0 } else { mask });
            return Err(Gap::Publication);
        };
        let renderer = read_at(capture, crate::jobidle::image_base(), RENDERER_PTR)
            .map(u64::from_le_bytes).filter(|&renderer| renderer != 0).ok_or(Gap::ConstructorDestination)?;
        let address = renderer.checked_add(offset).ok_or(Gap::ConstructorDestination)?;
        let (generation, recipe) = presets().read(address, stamp, None)?;
        source = Some((address, generation));
        recipe
    })();
    materials().stage(address, stamp, recipe, Phase::Material { frame, selectors, separate_mask, source },
        |added| args.registered(1, added))?;
    Ok(())
}

fn publish_material(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let stamp = Stamp::capture(args, capture.mapping());
    let material = args.gpr(if args.site == LOAD_DONE { 3 } else { 13 });
    let address = material.checked_add(MATERIAL_RECORD).ok_or(Loss::Mapping)?;
    materials().pending(address, stamp, |entry| {
        let Phase::Material { frame, selectors, source, .. } = entry.phase else {
            return Err(Loss::Generation);
        };
        if frame != args.gpr(5) {
            return Err(Loss::Generation);
        }
        if let Some((source, generation)) = source
            && !presets().read(source, stamp, None).is_ok_and(|(current, _)| current == generation)
        {
            entry.recipe = Err(Gap::Publication);
        }
        entry.phase = Phase::Published { selectors };
        args.registered(1, false);
        Ok(())
    })?;
    Ok(())
}

fn selection(
    args: &HookArgs<'_>, capture: &Capture<State>, address: u64, five: bool,
) -> (Selection, Result<(), Gap>) {
    let mut selected = Selection {
        address, material: None, technique: None, selectors: None,
        branch: Branch::DirectSetter, publication: None, five,
    };
    let Some(caller) = args.entry_rsp().and_then(|rsp| return_rva(capture, rsp, 0)) else {
        return (selected, Err(Gap::SetterSource));
    };
    let material_return = if five { 0xa84e93 } else { 0xa84ea4 };
    if caller != material_return {
        return (selected, Ok(()));
    }
    let material = args.gpr(14);
    selected.material = Some(material);
    selected.selectors = selectors(capture, material);
    selected.technique = if five {
        read_at(capture, args.gpr(15), 0x138).map(i32::from_le_bytes)
    } else {
        Some(args.gpr(0) as i32)
    };
    selected.branch = if five {
        Branch::Five
    } else if selected.technique == Some(10) {
        Branch::Technique10
    } else if material.checked_add(MATERIAL_RECORD) == Some(address) {
        Branch::Material
    } else {
        Branch::Preset
    };
    let consistent = match (selected.branch, selected.selectors, selected.technique) {
        (Branch::Technique10, _, Some(10)) => Ok(()),
        (_, None, _) => Err(Gap::SelectorRead),
        (_, _, None) => Err(Gap::SelectorRead),
        (Branch::Material, Some(kind), _) if kind.kind != 7 && kind.blend != 7 => Ok(()),
        (Branch::Preset, Some(kind), _) if kind.blend == 7 => Ok(()),
        (Branch::Five, Some(kind), Some(technique)) if technique != 10 && kind.kind == 7 && kind.blend != 7 => Ok(()),
        _ => Err(Gap::SetterSource),
    };
    (selected, consistent)
}

fn apply_setter(args: &HookArgs<'_>, capture: &Capture<State>) -> Result<(), CaptureFailure> {
    let five = args.site == FIVE_SET;
    let stamp = Stamp::capture(args, capture.mapping());
    let address = args.gpr(6);
    let mask = read_at(capture, address, if five { 0x28 } else { 8 }).map(u32::from_le_bytes);
    let (mut selected, source) = selection(args, capture, address, five);
    let receipt = source.and_then(|()| {
        if selected.branch == Branch::Material {
            materials().read(selected.address, stamp, selected.selectors)
        } else {
            presets().read(selected.address, stamp, None)
        }
    });
    let recipe = receipt.and_then(|(generation, recipe)| {
        selected.publication = Some(generation);
        recipe
    });
    capture.apply(args.gpr(7), |state, _| state.apply(five, recipe, mask, selected))
}

const fn field(name: &'static str, slot: Option<u8>, lower: LowerLeaf, next_rva: u32) -> Field {
    Field { name, source: Source::Title, slot, face: None, lower, next_rva, resolve: None }
}

/// Each slot's whole control word, slotless so a walk-level reader can name it (`Control::word`).
pub(super) const CONTROLS: [&str; 8] = [
    "blend.control.0", "blend.control.1", "blend.control.2", "blend.control.3",
    "blend.control.4", "blend.control.5", "blend.control.6", "blend.control.7",
];

const fn fields() -> [Field; 72] {
    let mut fields = [field("blend.record", None, LowerLeaf::Missing("blend_record_receipt_missing"), 0x9113a0); 72];
    fields[1] = field("write.masks", None, LowerLeaf::WriteMasks, 0x9113a0);
    let mut slot = 0;
    while slot < 8 {
        let names = ["blend.enable", "blend.color.op", "blend.color.src", "blend.color.dst",
            "blend.alpha.op", "blend.alpha.src", "blend.alpha.dst"];
        let mut leaf = 0;
        while leaf < names.len() {
            fields[2 + slot * names.len() + leaf] =
                field(names[leaf], Some(slot as u8), LowerLeaf::Missing("blend_slot_receipt_missing"), 0x9113a0);
            leaf += 1;
        }
        slot += 1;
    }
    fields[58] = field("blend.constant.r", None, LowerLeaf::Missing("blend_constants_receipt_missing"), 0x9113a0);
    fields[59] = field("blend.constant.g", None, LowerLeaf::Missing("blend_constants_receipt_missing"), 0x9113a0);
    fields[60] = field("blend.constant.b", None, LowerLeaf::Missing("blend_constants_receipt_missing"), 0x9113a0);
    fields[61] = field("blend.constant.a", None, LowerLeaf::Missing("blend_constants_receipt_missing"), 0x9113a0);
    fields[62] = field("blend.logic.enable", None, LowerLeaf::Missing("logic_op_receipt_missing"), 0x9113a0);
    fields[63] = field("blend.logic.op", None, LowerLeaf::Missing("logic_op_receipt_missing"), 0x9113a0);
    let mut slot = 0;
    while slot < 8 {
        fields[64 + slot] = field(CONTROLS[slot], None, LowerLeaf::Missing("blend_control_witness_leaf_missing"), 0x9113a0);
        slot += 1;
    }
    fields
}

pub(super) static FIELDS: &[Field] = &fields();

pub(super) fn project(field: &Field, state: Option<&State>, _: &FrozenMember<'_>) -> FieldState<Value> {
    project_state(field, state)
}

fn project_state(field: &Field, state: Option<&State>) -> FieldState<Value> {
    let unreadable = |reason, next_rva| FieldState::Unreadable(TraceId { reason, next_rva });
    let Some(state) = state else { return FieldState::Unseen };
    let next_rva = if state.selection.is_some_and(|select| select.five) {
        FIVE_SET as u32
    } else {
        field.next_rva
    };
    let Some(slot) = field.slot else {
        if let Some(slot) = CONTROLS.iter().position(|name| *name == field.name) {
            return state.slots[slot].map_or_else(|gap| FieldState::Unreadable(gap.trace(next_rva)),
                |control| FieldState::Read(Value::U32(control.word())));
        }
        return match field.name {
            "write.masks" => state.mask.map_or_else(
                || FieldState::Unreadable(Gap::SetterMask.trace(next_rva)), |mask| FieldState::Read(Value::U32(mask)),
            ),
            "blend.record" => {
                if let Some(gap) = state.slots.iter().find_map(|slot| slot.as_ref().err()) {
                    return FieldState::Unreadable(gap.trace(next_rva));
                }
                unreadable("semantic_blend_record_value_missing", next_rva)
            }
            "blend.logic.enable" | "blend.logic.op" => unreadable("blend_logic_reaching_setter_unknown", next_rva),
            _ => unreadable("blend_constant_reaching_setter_unknown", next_rva),
        };
    };
    let value = match state.slots[usize::from(slot)] {
        Ok(value) => value,
        Err(gap) => return FieldState::Unreadable(gap.trace(next_rva)),
    };
    let factor = |word: u8| tables::blend_factor(u32::from(word)).map(|factor| factor.as_raw());
    let op = |word: u8| tables::blend_op(u32::from(word)).map(|op| op.as_raw());
    let mapped = match field.name {
        "blend.enable" => return FieldState::Read(Value::Bool(value.enabled)),
        "blend.color.op" => op(value.rgb.op),
        "blend.color.src" => factor(value.rgb.src),
        "blend.color.dst" => factor(value.rgb.dst),
        "blend.alpha.op" => op(value.alpha.op),
        "blend.alpha.src" => factor(value.alpha.src),
        "blend.alpha.dst" => factor(value.alpha.dst),
        _ => return unreadable("blend_unknown_leaf", next_rva),
    };
    mapped.map_or_else(|why| unreadable(why.0, next_rva), |value| FieldState::Read(Value::I32(value)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selector_jump_table_fingerprint_matches_the_title() {
        // Eight little-endian rel32 entries from the read-only table.
        let entries = [
            0xfe573d13u32, 0xfe573da5, 0xfe573d7b, 0xfe573d01,
            0xfe573d8d, 0xfe573d25, 0xfe573d3d, 0xfe573d01,
        ];
        let bytes: [u8; 32] = std::array::from_fn(|i| entries[i / 4].to_le_bytes()[i % 4]);
        let fingerprint = CALLERS.iter().find(|item| item.rva == 0x25106e8).unwrap();
        assert_eq!(fingerprint.len, bytes.len());
        let measured = crate::titlefix::fnv1a(&bytes);
        assert_eq!(fingerprint.hash, measured);
        assert_ne!(measured, 0xc8ba8a8a3677d75c);
    }

    fn selected(five: bool) -> Selection {
        Selection {
            address: 0x1000, material: None, technique: None, selectors: None,
            branch: Branch::DirectSetter, publication: None, five,
        }
    }

    fn multi(rows: &[[u32; 6]], mask: u32) -> Recipe {
        let mut bytes = [0; 120];
        for (index, word) in rows.iter().flatten().enumerate() {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        Recipe::five(rows.len() as u32, &bytes[..rows.len() * 24], mask).unwrap()
    }

    fn leaf(name: &str, slot: Option<u8>) -> &'static Field {
        FIELDS.iter().find(|field| field.name == name && field.slot == slot).unwrap()
    }

    #[test]
    fn broadcast_then_five_replaces_full_mask_and_retains_tail() {
        let mut state = State::default();
        let broadcast = control([0x20, 4, 1], [0x20, 4, 1], false);
        state.apply(false, Ok(Recipe::broadcast(broadcast, 0xf0f0_f0f0)), Some(0xf0f0_f0f0), selected(false));
        let frozen = state;
        let five = multi(&[
            [0, 4, 5, 0x40, 1, 5], [0, 4, 5, 0, 4, 5], [0, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 0], [0x80, 1, 5, 0x60, 1, 5],
        ], 0x9210_760f);
        state.apply(true, Ok(five), Some(0x9210_760f), selected(true));
        assert_eq!(state.slots[..5], five.rows);
        assert_eq!(state.slots[5..], [broadcast; 3]);
        assert_eq!(frozen.slots, [broadcast; 8]);
        assert_eq!(frozen.mask, Some(0xf0f0_f0f0));
        assert_eq!(project_state(leaf("write.masks", None), Some(&state)), FieldState::Read(Value::U32(0x9210_760f)));
        assert_eq!(project_state(leaf("blend.enable", Some(2)), Some(&state)), FieldState::Read(Value::Bool(false)));
    }

    #[test]
    fn separate_alpha_uses_its_own_inputs_and_forces_blend_enable() {
        let mut state = State::default();
        let row = control([0, 1, 0], [0x80, 4, 5], true);
        state.apply(false, Ok(Recipe::broadcast(row, 7)), Some(7), selected(false));
        use ash::vk::{BlendFactor, BlendOp};
        let project = |name| project_state(leaf(name, Some(3)), Some(&state));
        assert_eq!(project("blend.enable"), FieldState::Read(Value::Bool(true)));
        assert_eq!(project("blend.color.op"), FieldState::Read(Value::I32(BlendOp::ADD.as_raw())));
        assert_eq!(project("blend.alpha.op"), FieldState::Read(Value::I32(BlendOp::REVERSE_SUBTRACT.as_raw())));
        assert_eq!(project("blend.alpha.src"), FieldState::Read(Value::I32(BlendFactor::SRC_ALPHA.as_raw())));
        assert_eq!(project("blend.alpha.dst"), FieldState::Read(Value::I32(BlendFactor::ONE_MINUS_SRC_ALPHA.as_raw())));
    }

    #[test]
    fn material_republication_keeps_the_old_member_and_rejects_stale_selectors() {
        let receipts = Receipts::<8>::new();
        let stamp = Stamp { epoch: 7, mapping: 2, producer: 3 };
        let address = 0x54b8;
        let a = Some(Selectors { kind: 1, blend: 0 });
        let b = Some(Selectors { kind: 1, blend: 6 });
        let publish = |selectors, recipe| {
            receipts.stage(address, stamp, Ok(recipe), Phase::Material {
                frame: 10, selectors, separate_mask: None, source: None,
            }, |_| {}).unwrap();
            assert_eq!(receipts.read(address, stamp, selectors).unwrap_err(), Gap::Publication);
            receipts.pending(address, stamp, |entry| {
                entry.phase = Phase::Published { selectors };
                Ok(())
            }).unwrap();
            receipts.read(address, stamp, selectors).unwrap()
        };
        let initial = Recipe::broadcast(control([0, 1, 0], [0, 1, 0], false), u32::MAX);
        let replacement = Recipe::broadcast(control([0, 4, 5], [0, 1, 5], true), 0);
        let (old_generation, old) = publish(a, initial);
        let mut state = State::default();
        state.apply(false, old, Some(u32::MAX), selected(false));
        let frozen = state;
        let (new_generation, new) = publish(b, replacement);
        assert_ne!(old_generation, new_generation);
        assert_eq!(receipts.read(address, stamp, a).unwrap_err(), Gap::SetterSource);
        state.apply(false, new, Some(0), selected(false));
        assert_eq!(frozen.slots, [initial.rows[0]; 8]);
        assert_eq!(state.slots, [replacement.rows[0]; 8]);
        assert_eq!(receipts.read(address, Stamp { epoch: 8, ..stamp }, b).unwrap_err(), Gap::BeforeCapture);
    }

    #[test]
    fn five_without_broadcast_names_each_unknown_tail_slot() {
        let mut state = State::default();
        let five = multi(&[[0, 1, 0, 0, 1, 0]], u32::MAX);
        assert_eq!(five.rows, [five.rows[0]; 5]);
        state.apply(true, Ok(five), Some(u32::MAX), selected(true));
        for slot in 5..8 {
            assert_eq!(project_state(leaf("blend.enable", Some(slot)), Some(&state)),
                FieldState::Unreadable(Gap::MissingTail.trace(FIVE_SET as u32)));
        }
        assert_eq!(project_state(leaf("blend.enable", Some(4)), Some(&state)), FieldState::Read(Value::Bool(false)));
    }

    #[test]
    fn slot_control_word_decodes_to_the_slots_own_equation_and_keeps_its_gap() {
        use ash::vk::{BlendFactor as B, BlendOp as O};
        let mut state = State::default();
        let five = multi(&[[0, 1, 0, 0x80, 4, 5], [0x20, 4, 5, 0x20, 4, 5]], 0xff);
        state.apply(true, Ok(five), Some(0xff), selected(true));
        let word = |slot: usize| match project_state(leaf(CONTROLS[slot], None), Some(&state)) {
            FieldState::Read(Value::U32(word)) => word,
            other => panic!("slot {slot}: {other:?}"),
        };
        // Separate alpha: its own fields, SEPARATE and ENABLE set (the alpha equation makes the slot blend).
        assert_eq!(word(0), 0x6584_0001);
        let e = tables::blend_equation(word(0)).unwrap();
        assert_eq!((e.src_color, e.color_op, e.dst_color), (B::ONE, O::ADD, B::ZERO));
        assert_eq!((e.src_alpha, e.alpha_op, e.dst_alpha), (B::SRC_ALPHA, O::REVERSE_SUBTRACT, B::ONE_MINUS_SRC_ALPHA));
        // Shared alpha: SEPARATE clear, the same equation either way.
        assert_eq!(word(1) & (1 << 29), 0);
        let e = tables::blend_equation(word(1)).unwrap();
        assert_eq!(tables::blend_equation(word(1) | (1 << 29)).unwrap(), e);
        assert_eq!((e.src_color, e.color_op, e.dst_color), (B::SRC_ALPHA, O::SUBTRACT, B::ONE_MINUS_SRC_ALPHA));
        assert_eq!((word(1) >> 30) & 1, 1);
        // The title repeats its last row through slot 4; slots 5 to 7 have no writer and keep the gap.
        assert_eq!(word(4), word(1));
        assert_eq!(project_state(leaf(CONTROLS[5], None), Some(&state)),
            FieldState::Unreadable(Gap::MissingTail.trace(FIVE_SET as u32)));
        assert_eq!(project_state(leaf(CONTROLS[0], None), None), FieldState::Unseen);
    }

    #[test]
    fn missing_recipe_leaves_independent_mask_readable() {
        let mut state = State::default();
        state.apply(false, Err(Gap::BeforeCapture), Some(0x87), selected(false));
        assert_eq!(project_state(leaf("write.masks", None), Some(&state)), FieldState::Read(Value::U32(0x87)));
        assert_eq!(project_state(leaf("blend.enable", Some(0)), Some(&state)),
            FieldState::Unreadable(Gap::BeforeCapture.trace(BROADCAST_SET as u32)));
    }

    #[test]
    fn another_publisher_cannot_revalidate_a_conflicting_address() {
        let receipts = Receipts::<8>::new();
        let stamp = Stamp { epoch: 7, mapping: 2, producer: 3 };
        let address = 0x54b8;
        let phase = Phase::Published { selectors: None };
        let recipe = Ok(Recipe::broadcast(control([0, 1, 0], [0, 1, 0], false), 7));
        receipts.stage(address, stamp, recipe, phase, |_| {}).unwrap();
        let other = Stamp { producer: 4, ..stamp };
        assert_eq!(receipts.read(address, other, None).unwrap_err(), Gap::Publisher);
        assert_eq!(receipts.stage(address, other, recipe, phase, |_| {}), Err(Loss::Writer));
        assert_eq!(receipts.read(address, stamp, None).unwrap_err(), Gap::Publisher);
        assert_eq!(receipts.stage(address, stamp, recipe, phase, |_| {}), Err(Loss::Writer));
    }

    #[test]
    fn lost_publication_does_not_change_an_applied_slot() {
        let receipts = Receipts::<8>::new();
        let stamp = Stamp { epoch: 7, mapping: 2, producer: 3 };
        let address = 0x54b8;
        let phase = Phase::Published { selectors: None };
        let row = control([0, 4, 5], [0, 4, 5], false);
        receipts.stage(address, stamp, Ok(Recipe::broadcast(row, 7)), phase, |_| {}).unwrap();
        let mut state = State::default();
        state.apply(false, receipts.read(address, stamp, None).unwrap().1, Some(7), selected(false));
        receipts.invalidate();
        assert_eq!(receipts.read(address, stamp, None).unwrap_err(), Gap::Invalidated);
        assert_eq!(state.slots, [row; 8]);
    }
}
