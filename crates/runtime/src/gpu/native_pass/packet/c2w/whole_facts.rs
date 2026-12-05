//! The live facts of a whole Spot pass (DRAFT-C2W-LIVEFACTS section 2, amendments F1 to F8 and H4): `LiveFacts`
//! implements `whole::Facts` from the producer seal's draw receipts (Title words) and the dp record (CardData words),
//! joined to the accepted entry by equality: the CP draw's `at`, the dp key's packet and the receipt's packet address
//! must be the same address, or the pass refuses `spot_draw_unread`.
//!
//! A word is a `Field::Read` only from a source that proves it: a receipt read at the title's own call (class Title),
//! or a record word read from the protected copy (class CardData, the reaching generation of its storage). Every value
//! with no traced source is `Field::Unreadable`, never a default: the render extent and the null colours (F5), the
//! pixel shader's T# words unless they came through `Builder::reference` (F6), the dynamic vertex flag, the index V#
//! and the stream table unless 7B's kept table of the draw's root call has it (F7; a refusal of the table is the draw's), the start instance,
//! and the setters' console reset evidence unless the census is complete. The record's own vetoes (a draw whose write
//! evidence is unknown) refuse by their own name.
//!
//! What a pass that passes here still needs from outside is refused by name at the step that needs it:
//! `slot_resolver_unbuilt` at the close's slot walk (`RefuseAllResolver`: no R-RES resolver answers the index and the
//! resources yet) and the attachment, colour, clear, boundary and HTILE proofs of the spot input (`Proved::Unproved`).
//! The bind evaluates each draw's guest words once and keeps them with what it read (`LiveDraw::words`); the close
//! settles those reads, resolves every draw's bindings in one walk and patches the info words (`resolve_slots`).
//! native: all values are guest words read once at the bind; the old core's registers only compare.
#![allow(dead_code)] // The live bind calls `LiveFacts::build`; the executor-side steps run only with a device.

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::Arc;

use ash::vk;

use super::prepare::spot::{self as prep, PacketKind, Proved};
use super::whole::{self, CloseResolver, DrawRegs, Facts, SlotClose};
use super::whole_inputs::BindInputs;
use crate::gpu::desc::Tsharp;
use crate::gpu::exec::open_pass::ReadKey;
use crate::gpu::exec::rres::{Placement, PlacementWalk};
use crate::gpu::images::{ImageKey, ProvenTarget};
use crate::gpu::native_pass::clip::stamp::reach::DrawKey;
use crate::gpu::native_pass::direct::{
    bindings::{Guest, GuestWords, PartWords},
    counts::C2Price,
    depth_slots::{self, CloseDraw, LiveStore, PassForms, Refused, ResolveRefusal, SlotArgs, SlotBound, SlotColour, SlotDraw,
        SlotPair, SlotPass, SlotRefusal, SlotResolver, SlotRun, SlotStore, SlotWords, Witness},
    record::{Class, Field, VertexStream, Version},
    ring::Uploaded,
    walk::PartRecorder,
};
use crate::gpu::native_pass::packet::{
    depth_pass as dp,
    spot::{DepthBranch, DrawReceipt, SealWindow, SpotPassCapture},
};
use crate::gpu::native_pass::readers::{StreamTable, TableRefusal};
use crate::gpu::native_pass::{setters, sw_feed};

/// The slot lowering's register list: the 27 pass words come first, the draw words after.
const PASS_WORDS: usize = 27;

// ---------------------------------------------------------------------------------------------
// Field builders

fn title<T>(value: T, serial: u64) -> Field<T> { Field::Read { value, class: Class::Title, version: Version::Receipt(serial) } }

fn card<T>(value: T, mapping: u64, generation: u64) -> Field<T> {
    Field::Read { value, class: Class::CardData, version: Version::Reaching { mapping, generation } }
}

fn unread<T>(field: &'static str, why: &'static str) -> Field<T> { Field::unreadable(field, why, 0) }

fn unread_refusal(field: &'static str) -> Refused { Refused { reason: SlotRefusal::StateUnread, field } }

fn refused_name(refused: Refused) -> &'static str { refused.name() }

/// The next RVA of the stream refusals: the stream selection check (`0xa23318`).
const STREAM_RVA: u32 = 0xa23318;

/// The draw's stream from 7B's kept table: the game's 11 V# and the table's address, versioned by the table's birth
/// stamp (`generation`, never 0: 0 is no identity and the field is unreadable). Pure over the parts, so a test needs
/// no receipt.
fn vertex_stream(words: [[u32; 4]; 11], source: u64, generation: u64, mapping: u64) -> Field<VertexStream> {
    if generation == 0 { return Field::unreadable("draw.stream", TableRefusal::BindingUnproven.name(), STREAM_RVA); }
    card(VertexStream { vsharp: words, pointer: source }, mapping, generation)
}

/// `draw.stream` of one draw: the kept table of its root call, or the refusal the table gave by its own name (no
/// table looked up is `slot_state_unread`). A row draw (return `0xab586f`) joins only when 7B's frame proof held;
/// its root call keeps no table, so it is the refusal 7B returns, never a table of another draw.
fn stream_field(stream: Option<&Result<StreamTable, TableRefusal>>, mapping: u64) -> Field<VertexStream> {
    match stream {
        Some(Ok(table)) => vertex_stream(table.words(), table.source(), table.generation(), mapping),
        Some(Err(why)) => Field::unreadable("draw.stream", why.name(), STREAM_RVA),
        None => Field::unreadable("draw.stream", TableRefusal::StateUnread.name(), STREAM_RVA),
    }
}

/// The index V# of one draw (fix 13): word 0 of 7B's kept stream table of the draw's root call, the one proven read of
/// it (the title's own 176 bytes, live and bound to its receipt, versioned by the table's birth stamp). The receipt's
/// own `index` is never taken: no producer proves it. A refused table is the draw's refusal under the table's name; no
/// table is `index_vsharp_unproven`, never a default.
fn index_field(stream: Option<&Result<StreamTable, TableRefusal>>, mapping: u64) -> Field<[u32; 4]> {
    match stream {
        Some(Ok(table)) => vertex_index(table.words()[0], table.generation(), mapping),
        Some(Err(why)) => Field::unreadable("draw.index", why.name(), STREAM_RVA),
        None => Field::unreadable("draw.index", INDEX_UNPROVEN, STREAM_RVA),
    }
}

/// The index V# of a kept table's slot 0, versioned by the table's birth stamp (0 is no identity: unreadable). Pure over
/// the parts, so a test needs no table.
fn vertex_index(words: [u32; 4], generation: u64, mapping: u64) -> Field<[u32; 4]> {
    if generation == 0 { return Field::unreadable("draw.index", TableRefusal::BindingUnproven.name(), STREAM_RVA); }
    card(words, mapping, generation)
}

/// The reason of an index V# with no proven read.
const INDEX_UNPROVEN: &str = "index_vsharp_unproven";

/// The name a refusal of the lowering is reported under. The lowering sees an unreadable `draw.stream` as
/// `slot_state_unread`; when the table refused, the table's own name stands (`slot_binding_unproven`,
/// `awaiting_g6_g7_proof`). Any other refusal keeps its name.
fn lowering_name(refused: Refused, receipt: &DrawReceipt) -> &'static str {
    match (refused.reason, refused.field, &receipt.stream) {
        (SlotRefusal::StateUnread, "draw.stream", Some(Err(why))) => why.name(),
        _ => refused.name(),
    }
}

/// One draw's record words: each of `CARD_REGS` as the draw saw it, with the reaching generation of its storage.
struct Context<'a> {
    record: &'a dp::Record,
    words: &'a [(u16, Result<dp::Word, dp::Refusal>); 43],
}

impl Context<'_> {
    /// The word of context register `register` and its storage's generation: None for a register nobody set (never a
    /// default), or one whose storage has no generation.
    fn word(&self, register: u16) -> Option<(u32, u64)> {
        let at = dp::CARD_REGS.iter().position(|&r| r == register)?;
        let word = self.words[at].1.as_ref().ok()?;
        let storage = self.record.word_storage(word)?;
        let generation = self.record.generation(storage);
        (generation != 0).then_some((word.value, generation))
    }

    fn field<const N: usize>(&self, registers: [u16; N], name: &'static str) -> Field<[u32; N]> {
        let mut values = [0u32; N];
        let mut generation = 0;
        for (slot, &register) in registers.iter().enumerate() {
            let Some((value, g)) = self.word(register) else { return unread(name, "register_unseeded") };
            if generation != 0 && g != generation { return unread(name, "generation_differs"); }
            generation = g;
            values[slot] = value;
        }
        card(values, self.record.mapping(), generation)
    }

    fn one(&self, register: u16, name: &'static str) -> Field<u32> {
        match self.field([register], name) {
            Field::Read { value, class, version } => Field::Read { value: value[0], class, version },
            Field::Unreadable { field, trace } => Field::Unreadable { field, trace },
        }
    }

    fn scissors(&self) -> Field<[(u32, u32); 4]> {
        match self.field([0x00c, 0x00d, 0x081, 0x082, 0x090, 0x091, 0x094, 0x095], "pass.scissors") {
            Field::Read { value: w, class, version } => Field::Read { value: [(w[0], w[1]), (w[2], w[3]), (w[4], w[5]), (w[6], w[7])], class, version },
            Field::Unreadable { field, trace } => Field::Unreadable { field, trace },
        }
    }

    /// The first 27 words as (value, generation): what every draw of the pass must share.
    fn pass_words(&self) -> [Option<(u32, u64)>; PASS_WORDS] {
        std::array::from_fn(|i| self.word(dp::CARD_REGS[i]))
    }
}

// ---------------------------------------------------------------------------------------------
// The pass state

/// The forms of the capture's draws (Title): any unclassified guard hit makes every count unreadable.
fn forms_of(capture: &SpotPassCapture) -> PassForms {
    let forms = capture.forms();
    let serial = capture.identity.bind_serial;
    let count = |n: u32, name: &'static str| -> Field<u32> {
        if forms.unclassified != 0 { unread(name, "draw_form_unclassified") } else { title(n, serial) }
    };
    PassForms {
        slot0: count(forms.slot0, "forms.slot0"),
        fade_walks: count(forms.fade_walks, "forms.fade_walks"),
        optional_drawers: count(forms.optional_drawers, "forms.optional_drawers"),
        indirect_multi: count(forms.indirect_multi, "forms.indirect_multi"),
    }
}

/// The console-reset evidence of a setter field and no record write to its registers (CardData: reset stands).
fn reset_of(record: &dp::Record, epoch: u64, field: setters::Field, registers: &[u16], name: &'static str) -> Field<bool> {
    if setters::summary(true, epoch, true).allow(field).is_err() { return unread(name, "console_reset_unproved"); }
    if !registers.iter().all(|&r| record.unwritten(r)) { return unread(name, "register_written"); }
    card(true, record.mapping(), generation_of_root(record))
}

fn generation_of_root(record: &dp::Record) -> u64 {
    record.lifetimes().first().map_or(0, |life| record.generation(life.storage))
}

/// The pass-level state from the first draw's words. `extent` and the colour slots have no traced source (F5).
fn slot_pass(record: &dp::Record, ctx: &Context<'_>, capture: &SpotPassCapture) -> SlotPass {
    SlotPass {
        forms: forms_of(capture),
        extent: unread("pass.extent", "render_extent_untraced"),
        colours_null: unread("pass.colours", "colour_slots_untraced"),
        clip: ctx.one(0x204, "pass.clip"),
        vte: ctx.one(0x206, "pass.vte"),
        viewport: ctx.field([0x10f, 0x110, 0x111, 0x112, 0x113, 0x114], "pass.viewport"),
        scissors: ctx.scissors(),
        depth_words: ctx.field([0x010, 0x011], "pass.depth_words"),
        controls: ctx.field([0x200, 0x10b], "pass.controls"),
        stencil: ctx.field([0x10c, 0x10d], "pass.stencil"),
        db_render: ctx.one(0x000, "pass.db_render"),
        samples: ctx.field([0x201, 0x292, 0x293, 0x2f8], "pass.samples"),
        sample_mask_reset: reset_of(record, capture.identity.epoch, setters::Field::SampleMask, &[0x30e, 0x30f], "pass.sample_mask"),
        alpha_to_coverage_reset: reset_of(record, capture.identity.epoch, setters::Field::AlphaToCoverage, &[0x2dc], "pass.alpha_to_coverage"),
    }
}

// ---------------------------------------------------------------------------------------------
// One draw

/// The words of one slot draw: the receipt's Title words, the record's CardData words. Nothing here defaults.
fn slot_words(record: &dp::Record, ctx: &Context<'_>, receipt: &DrawReceipt, capture: &SpotPassCapture,
    key: &DrawKey) -> Result<SlotWords, Refused>
{
    let serial = receipt.serial;
    let words = record.draw_words(key).map_err(|_| unread_refusal("draw.range"))?;
    // The title's draw record and the packet it wrote must agree: a draw whose range differs is vetoed.
    if receipt.draw_range != [words.offset.value, words.count.value] { return Err(unread_refusal("draw.range")); }
    let pair = receipt.pair.as_ref().ok_or_else(|| unread_refusal("pair"))?;
    let slot_pair = SlotPair { id: pair.0, vs: pair.1, ps: pair.2 };
    let mapping = record.mapping();
    let instances = record.word_storage(&words.instances).map(|s| record.generation(s)).filter(|&g| g != 0)
        .map(|g| card(words.instances.value, mapping, g));
    let colour = {
        let target = ctx.word(0x08e);
        let blends: Option<Vec<(u32, u64)>> = (0x1e0u16..=0x1e7).map(|r| ctx.word(r)).collect();
        match (target, blends) {
            (Some((target_mask, g)), Some(blends)) if blends.iter().all(|&(_, bg)| bg == g) => {
                let blend_enable = blends.iter().enumerate().fold(0u8, |bits, (i, &(w, _))| bits | (((w >> 30) & 1) as u8) << i);
                card(SlotColour { target_mask, blend_enable }, mapping, g)
            }
            _ => unread("draw.colour", "register_unseeded"),
        }
    };
    let wireframe = capture.wireframe_override().map_or_else(|| unread("draw.wireframe", "raster_source_unread"),
        |on| title(u8::from(on), serial));
    Ok(SlotWords {
        slot: receipt.slot,
        technique: title(receipt.technique, serial),
        row_flags: title(receipt.row_flags, serial),
        encoder_flags: title(receipt.encoder_flags, serial),
        // F7: no traced read of the part's dynamic-vertex word; never `title(false)`.
        dynamic_vertex: unread("draw.dynamic_vertex", "dynamic_vertex_untraced"),
        primitive: title(receipt.primitive, serial),
        draw_range: title(receipt.draw_range, serial),
        // Fix 13: the index V# comes from a proven read (the kept stream table's slot 0) or is unreadable.
        index: index_field(receipt.stream.as_ref(), mapping),
        // F7: 7B's kept stream table of the draw's root call (the title receipt only compares; the table is the game's
        // own 176 bytes, live and bound to its receipt), or its refusal by name.
        stream: stream_field(receipt.stream.as_ref(), mapping),
        // The instance count is the record's NUM_INSTANCES word; the start instance and the vertex offset have no
        // traced source, so the arguments are unreadable as a whole.
        args: match instances {
            Some(_) => unread::<SlotArgs>("draw.args", "start_instance_untraced"),
            None => unread::<SlotArgs>("draw.args", "num_instances_unread"),
        },
        root: receipt.root.map_or_else(|| unread("draw.root", "root_table_untraced"), |root| title(root, serial)),
        raster_mode: ctx.one(0x205, "draw.raster_mode"),
        wireframe,
        poly: ctx.field([0x2df, 0x2e0, 0x2e1, 0x2e2, 0x2e3], "draw.poly"),
        colour,
        shader_control: ctx.one(0x203, "draw.shader_control"),
        pair: slot_pair,
    })
}

// ---------------------------------------------------------------------------------------------
// The resolver (R-RES's native one is not built)

/// The name every call of `RefuseAllResolver` refuses under.
pub(in crate::gpu) const RESOLVER_UNBUILT: &str = "slot_resolver_unbuilt";

/// The resolver production runs until R-RES's native resolver (rres_slot.rs) lands: it refuses every call by name and
/// places nothing, so a pass reaching the close's slot walk refuses `slot_resolver_unbuilt`, never a guessed binding.
pub(in crate::gpu) struct RefuseAllResolver;

impl SlotResolver for RefuseAllResolver {
    fn index(&mut self, _: crate::gpu::native_pass::direct::derive::Index)
        -> Result<crate::gpu::native_pass::direct::walk::IndexBinding, ResolveRefusal> { Err(ResolveRefusal(RESOLVER_UNBUILT)) }

    fn resource(&mut self, _: &crate::gpu::native_pass::direct::plan::LoweredResource, _: &rdna::translate::ResSpec, _: bool, _: &[u32])
        -> Result<(crate::gpu::native_pass::direct::bindings::Descriptor, [u32; crate::gpu::native_pass::direct::bindings::INFO_DWORDS]), ResolveRefusal>
    { Err(ResolveRefusal(RESOLVER_UNBUILT)) }
}

impl CloseResolver for RefuseAllResolver {
    fn finish(self) -> Option<(PlacementWalk, Vec<Placement>)> { None }
}

// ---------------------------------------------------------------------------------------------
// The facts

struct LiveDraw {
    /// The guest address of the draw packet (the join key).
    packet: u64,
    /// The register words the lowering took (compared with the CP's, per draw).
    witness: Witness,
    draw: SlotDraw,
    /// The store handle the draw was lowered under; the close's lookup must find the same one. A number, not a handle
    /// to anything: the open pass holds no store reference.
    handle: u16,
    /// What the bind evaluated and read for this draw, kept to the close: settled there, then the resolve takes its
    /// descriptors' raw words from it (fix 11).
    words: PartWords,
    /// Where the bind packed the draw's stage blocks.
    bound: SlotBound,
    /// The run the close's resolve made; `start_part` takes it.
    run: RefCell<Option<SlotRun>>,
    /// A pixel stage with resources: their T# words have no read through `Builder::reference`.
    reads_unread: bool,
}

/// The executor-side recording of the part: made at `start_part`, after the room was settled.
struct Part {
    recorder: PartRecorder,
    price: C2Price,
}

pub(in crate::gpu) struct LiveFacts {
    key: sw_feed::PassKey,
    capture: Arc<SpotPassCapture>,
    record: Arc<dp::Record>,
    target: Result<ProvenTarget, &'static str>,
    clear: bool,
    draws: Vec<LiveDraw>,
    /// The part's SGPR block as the bind packed it (info words zero): its length is the room the pass needs.
    packed: Vec<u32>,
    /// The mapping generation the bind read the words under: the close refuses a pass whose mapping moved.
    map_gen: u64,
    /// The block with the info words patched in, made by the close's resolve: what is staged and uploaded.
    resolved: OnceCell<Vec<u32>>,
    /// The T#s the resolve found, waiting for the commit.
    pending: RefCell<Vec<(Tsharp, u64)>>,
    /// The T#s the draws sample, filled after the commit (`slots_committed`).
    sampled: OnceCell<Vec<(Tsharp, u64)>>,
    part: RefCell<Option<Part>>,
    started: Cell<bool>,
}

impl LiveFacts {
    /// Builds the facts at the bind: the seal's capture (looked up once, the census counts it), the record from
    /// `inputs`, then the lowering of every draw and the evaluation of its guest words. Nothing is resolved here: the
    /// bindings are the close's. A refusal names the first thing that is missing or does not hold.
    pub(in crate::gpu) fn live(win: &SealWindow, capture: Arc<SpotPassCapture>, inputs: &BindInputs) -> Result<Self, &'static str> {
        // (The mapping generation before the reader's own: a move between them only makes the close refuse.)
        let map_gen = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let mut guest = Guest::new();
        Self::build_over(depth_slots::armed(), win, Arc::clone(&inputs.record), capture, &LiveStore, &mut guest, map_gen)
    }

    /// The build over an explicit record, store and guest words (a test's); `map_gen` is the mapping generation the
    /// guest words are read under.
    pub(in crate::gpu) fn build_over<S: SlotStore>(
        armed: bool, win: &SealWindow, record: Arc<dp::Record>, capture: Arc<SpotPassCapture>, store: &S,
        guest: &mut dyn GuestWords, map_gen: u64,
    ) -> Result<Self, &'static str> {
        // The record was built over this very capture (the join is by identity, not by lookup order).
        if !std::ptr::eq(record.capture(), &*capture) && !same_pass(record.capture(), &capture) { return Err(dp::Refusal::Identity.name()); }
        if let Some(refusal) = capture.refusals.first() { return Err(refusal.name()); }
        if capture.identity.bind_serial != win.bind_serial || capture.identity.producer != win.producer { return Err(dp::Refusal::Identity.name()); }
        record.terminal_veto().map_err(dp::Refusal::name)?;

        // The equality join: every draw the dp record holds in the pass has the capture's receipt at its address, and the
        // capture holds no draw the record does not (a title draw with no packet, or a packet the record never saw).
        let draws: Vec<&dp::Draw> = record.pass_draws().collect();
        if capture.draws().iter().any(|d| !d.emitted) { return Err("spot_draw_unread"); }
        let emitted = capture.draws().iter().filter(|d| d.emitted).count();
        if emitted != draws.len() { return Err("spot_draw_unread"); }
        let mut receipts = Vec::with_capacity(draws.len());
        for draw in &draws {
            let receipt = capture.receipt_at(draw.key.packet).ok_or("spot_draw_unread")?;
            if draw.at.packet != draw.key.packet { return Err("spot_draw_unread"); }
            receipts.push(receipt);
        }

        // Each draw's context, in packet order. The 27 pass words must be the same words at every draw.
        let mut contexts = Vec::with_capacity(draws.len());
        for draw in &draws {
            let words = record.draw_context(&draw.key).map_err(dp::Refusal::name)?;
            contexts.push(Context { record: &record, words });
        }
        let first = contexts.first().ok_or("spot_draw_unread")?;
        let pass_words = first.pass_words();
        if contexts.iter().skip(1).any(|c| c.pass_words() != pass_words) { return Err(unread_refusal("pass.words").name()); }

        let pass = slot_pass(&record, first, &capture).check_armed(armed).map_err(refused_name)?;
        let target = target_of(&capture, first);
        let clear = capture.clear.outcome == Some(crate::gpu::native_pass::packet::spot::ClearOutcome::Fills) && !record.clear().is_empty();

        let mut lowered = Vec::with_capacity(draws.len());
        let mut packed = Vec::new();
        for ((draw, receipt), ctx) in draws.iter().zip(&receipts).zip(&contexts) {
            let words = slot_words(&record, ctx, receipt, &capture, &draw.key).map_err(refused_name)?;
            let slot = SlotDraw::from_words_armed(armed, &pass, &words).map_err(|refused| lowering_name(refused, receipt))?;
            let stored = slot.lookup(store).map_err(refused_name)?;
            // The draw's own words, kept to the close (the bind only evaluates and checks the shape).
            let mut kept = PartWords::default();
            let bound = slot.bind(&stored, guest, &mut kept, &mut packed).map_err(refused_name)?;
            let reads_unread = stored.lowered.pixel.as_ref().is_some_and(|(stage, _)| !stage.resources.is_empty());
            lowered.push(LiveDraw { packet: draw.key.packet, witness: slot.witness, draw: slot, handle: stored.handle, words: kept,
                bound, run: RefCell::new(None), reads_unread });
        }
        Ok(Self {
            key: sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial },
            capture, record, target, clear, draws: lowered, packed, map_gen, resolved: OnceCell::new(),
            pending: RefCell::new(Vec::new()), sampled: OnceCell::new(), part: RefCell::new(None), started: Cell::new(false),
        })
    }
}

/// The same producer pass: the identity the seal looked up and the one the record was built over.
fn same_pass(a: &SpotPassCapture, b: &SpotPassCapture) -> bool {
    a.identity.epoch == b.identity.epoch && a.identity.producer == b.identity.producer && a.identity.bind_serial == b.identity.bind_serial
        && a.identity.cb == b.identity.cb && a.identity.mapping == b.identity.mapping
}

/// The depth target from the capture's depth pair table (the title's own words, as `exec::draw::depth_surface` reads
/// them from the CP), cross-checked with the record's DB_Z_INFO and DB_STENCIL_INFO words. The image cache's key is the
/// surface's own (an aliased image would fail the claim by name). The view is the attachment view of the surface's mip
/// and slice. The planes' lengths need the surface's guest extent, which no function here gives, so `planes` is None and
/// the backing claim refuses `PlanesUnchecked` by R-RES's own name.
fn target_of(capture: &SpotPassCapture, ctx: &Context<'_>) -> Result<ProvenTarget, &'static str> {
    let slice = match capture.depth.as_ref() {
        Some(DepthBranch::Owner { depth: Some(slice), .. }) | Some(DepthBranch::NullTemplate { depth: Some(slice) }) => slice,
        _ => return Err(whole::name::TARGET_UNPROVED),
    };
    let reg = |tag: u32| slice.pairs.iter().find(|p| p[0] == tag).map(|p| p[1]);
    let get = |tag: u32| reg(tag).ok_or(whole::name::TARGET_UNPROVED);
    let (zinfo, sinfo) = (get(0x10)?, get(0x11)?);
    if ctx.word(0x010).map(|w| w.0) != Some(zinfo) || ctx.word(0x011).map(|w| w.0) != Some(sinfo) {
        return Err(whole::name::TARGET_DIFFERS);
    }
    let format = match (zinfo & 3, sinfo & 1) {
        (1, 0) => vk::Format::D16_UNORM,
        (3, 0) => vk::Format::D32_SFLOAT,
        (_, 1) => vk::Format::D32_SFLOAT_S8_UINT,
        _ => return Err(whole::name::TARGET_UNPROVED),
    };
    let stencil_base = (u64::from(get(0x13)?) << 8) | ((u64::from(get(0x1b)?) & 0xff) << 40);
    let base = if zinfo & 3 != 0 { (u64::from(get(0x12)?) << 8) | ((u64::from(get(0x1a)?) & 0xff) << 40) } else { stencil_base };
    let (size, view) = (get(0x07)?, get(0x02)?);
    let slice_first = (view & 0x7ff) | (((view >> 11) & 3) << 11);
    let slice_last = ((view >> 13) & 0x7ff) | (((view >> 30) & 3) << 11);
    let (mip, layer) = ((view >> 26) & 0xf, slice_first);
    let key = ImageKey { base, format, width: (size & 0x3fff) + 1, height: ((size >> 16) & 0x3fff) + 1,
        layers: slice_last.max(slice_first) + 1, levels: ((zinfo >> 16) & 0xf) + 1, ty3d: false, cube: false };
    if base == 0 || mip >= key.levels || layer >= key.layers { return Err(whole::name::TARGET_UNPROVED); }
    // (`images::attachment_view_key`: the attachment view of one mip and one layer.)
    let view_key = (format, vk::ImageViewType::TYPE_2D, mip, 1, layer, 1, [4u8, 5, 6, 7], 2u8);
    Ok(ProvenTarget { key, view_key, mip, layer, planes: None })
}

impl Facts for LiveFacts {
    fn target(&self) -> Result<ProvenTarget, &'static str> { self.target }

    fn clear_expected(&self) -> bool { self.clear }

    fn draw_reads(&mut self, ordinal: u32, at: u64) -> Result<Vec<ReadKey>, &'static str> {
        let draw = self.draws.get(ordinal as usize).ok_or("spot_draw_unread")?;
        // The join: the CP's draw is at the address the record and the receipt name.
        if draw.packet != at { return Err("spot_draw_unread"); }
        if draw.reads_unread { return Err(whole::name::READS_UNREAD); }
        Ok(Vec::new())
    }

    fn witness_regs(&self) -> &'static [u16] { &dp::WITNESS_REGS }

    fn spot_input<'a>(&'a self, draws: &[DrawRegs], admitted: &'a [PacketKind]) -> Result<prep::SpotInput<'a>, &'static str> {
        let _ = admitted;
        if draws.len() != self.draws.len() { return Err(whole::name::DRAW_COUNT); }
        if draws.iter().zip(&self.draws).any(|(d, l)| d.at != l.packet) { return Err("spot_draw_unread"); }
        let identity = self.capture.identity;
        let z_written = self.draws.iter().any(|d| d.draw.ds.facts().z_write);
        let s_written = self.draws.iter().any(|d| d.draw.ds.facts().s_write);
        Ok(prep::SpotInput {
            pass_id: identity.bind_serial,
            bind_serial: Proved::Yes(identity.bind_serial),
            fade_return: self.capture.fade_return.map_or(Proved::Unproved("fade_return_unread"), Proved::Yes),
            // The attachment's views, the colour slots, the executed clear and the boundary have no derivation from the
            // receipts and the record yet: each is unproved by name, and the preparation refuses it.
            attachment: Proved::Unproved("attachment_unproved"),
            colours_absent: Proved::Unproved("colours_unproved"),
            clear: Proved::Unproved("clear_unproved"),
            boundary: Proved::Unproved("boundary_unproved"),
            samples: super::loadop::Samples { constructor_selector: None, view: None, raster: None },
            resolve: Proved::Absent,
            prior_depth: Proved::Unproved("depth_contents_unproved"),
            prior_stencil: Proved::Unproved("depth_contents_unproved"),
            draw_depth_written: Proved::Yes(z_written),
            draw_stencil_written: Proved::Yes(s_written),
            htile: Proved::Unproved("htile_state_unproved"),
            consumers: Proved::Absent,
            feed_gen: Proved::Unproved("depth_feed_order_unproved"),
            guest_writes: Proved::Yes(&[]),
        })
    }

    fn lowered_witness(&self, ordinal: u32) -> Option<Vec<(u16, u32)>> {
        self.draws.get(ordinal as usize).map(|d| d.witness.words().to_vec())
    }

    fn sgpr_need(&self) -> usize { 4 * self.packed.len() }

    /// The block with the info words patched: empty until the close's resolve made it (nothing stages the bind's).
    fn sgpr_words(&self) -> &[u32] { self.resolved.get().map_or(&[], Vec::as_slice) }

    fn sampled(&self) -> &[(Tsharp, u64)] { self.sampled.get().map_or(&[], Vec::as_slice) }

    /// The close's resolve: the draws' kept reads settled first (the mapping must be the one they were read under),
    /// then every draw resolved in packet order into its run, the info words patched into a copy of the bind's block.
    /// A refusal is the lowering's or the resolver's own name; the runs and the block are made only if all hold.
    fn resolve_slots(&self, close: SlotClose<'_>) -> Result<(), &'static str> {
        let SlotClose { resolver, settle, guest, store, map_gen } = close;
        if map_gen != self.map_gen { return Err(SlotRefusal::WordsUnsettled.name()); }
        if self.resolved.get().is_some() { return Err(whole::name::UNSUPPRESSIBLE); }
        let items: Vec<CloseDraw<'_>> = self.draws.iter()
            .map(|d| CloseDraw { draw: &d.draw, bound: &d.bound, words: &d.words, handle: d.handle }).collect();
        let mut packed = self.packed.clone();
        let (runs, sampled) = depth_slots::close_draws(&items, store, resolver, settle, guest, &mut packed).map_err(refused_name)?;
        for (draw, run) in self.draws.iter().zip(runs) { *draw.run.borrow_mut() = Some(run); }
        // (The label of a sampled T# is for the hazard check's messages only; the bind keeps no T# address.)
        *self.pending.borrow_mut() = sampled.into_iter().map(|t| (t, 0)).collect();
        self.resolved.set(packed).map_err(|_| whole::name::UNSUPPRESSIBLE)
    }

    /// After the one commit: the T#s the draws sample are the hazard check's list.
    fn slots_committed(&self) {
        let _ = self.sampled.set(std::mem::take(&mut *self.pending.borrow_mut()));
    }

    fn start_part(&self, uploaded: Uploaded) -> Result<(), &'static str> {
        let ctx = crate::gpu::vk::try_ctx().ok_or("pass_no_device")?;
        let direct = ctx.direct.as_ref().ok_or("pass_no_device")?;
        let mut recorder = PartRecorder::new(direct.capabilities);
        recorder.start(uploaded);
        for draw in &self.draws {
            draw.run.borrow_mut().take().ok_or(whole::name::UNSUPPRESSIBLE)?.push(&mut recorder);
        }
        *self.part.borrow_mut() = Some(Part { recorder, price: C2Price::new(false) });
        self.started.set(true);
        Ok(())
    }

    fn append(&self, cb: vk::CommandBuffer, ordinal: u64, cold: bool) -> prep::DrawPos {
        let _ = cold;
        let mut part = self.part.borrow_mut();
        let part = part.as_mut().expect("start_part ran before the draws");
        let ctx = crate::gpu::vk::try_ctx().expect("start_part found the device");
        let direct = ctx.direct.as_ref().expect("start_part found the direct device");
        let draw = &self.draws[ordinal as usize].draw;
        // SAFETY: the close claimed `cb` (`defer::claim`) with room reserved for the part, as `issue` requires.
        let recorded = unsafe { depth_slots::append(&mut part.recorder, cb, &ctx.device, direct, ordinal as usize, draw, &mut part.price) };
        debug_assert!(recorded, "a prepared run records");
        // The position is the executor's (`Backend::draw_end`), which the close substitutes.
        prep::DrawPos { batch: 0, uses: 0 }
    }

    fn pair_copy(&self, at: u64) -> Option<(u64, Vec<u32>)> {
        let (index, block) = self.record.blocks().iter().enumerate().find(|(_, b)| b.command.packet == at)?;
        let pairs = self.record.pairs(index)?;
        Some((block.table, pairs.iter().flatten().copied().collect()))
    }

    fn pair_check(&self, at: u64, live: &[u32]) -> Result<(), &'static str> {
        let index = self.record.blocks().iter().position(|b| b.command.packet == at).ok_or(dp::Refusal::PairWindow.name())?;
        self.record.pair_live(index, live).map_err(dp::Refusal::name)
    }

    fn key(&self) -> sw_feed::PassKey { self.key }
}


#[cfg(test)]
mod tests {
    use super::*;
    use super::super::whole_inputs::tests as fx;
    use crate::gpu::native_pass::packet::spot::DrawReceipt;

    fn receipt(packet: u64, emitted: bool) -> DrawReceipt {
        DrawReceipt { serial: 1, slot: 1, packet, emitted, row: 0, part: 0, technique: 0, row_flags: 0, encoder_flags: 0,
            primitive: 4, draw_range: [0, 3], root: None, index: None, stream: None, pair: None }
    }

    /// The pass's one draw packet (after the 16-byte pair header).
    const DRAW_AT: u64 = fx::ROOT + 16;

    fn build(armed: bool, draws: Vec<DrawReceipt>) -> Result<LiveFacts, &'static str> {
        let memory = fx::Memory::new();
        let inputs = fx::walk(&fx::proved(), &memory, fx::MAP_GEN).expect("the proved pass walks");
        let mut guest = Guest::new();
        LiveFacts::build_over(armed, &fx::window(), Arc::clone(&inputs.record), fx::capture_with(draws), &LiveStore, &mut guest, 1)
    }

    #[test]
    fn the_join_is_by_equal_packet_address_or_the_pass_refuses_spot_draw_unread() {
        // A receipt at the draw's own address joins: the pass goes on to the facts the receipts and the record cannot yet
        // give (F5: the render extent has no traced source), and refuses by that field's own name.
        assert_eq!(build(true, vec![receipt(DRAW_AT, true)]).err(), Some("slot_state_unread"));
        // A receipt near the packet, not at it, is not a join (equality, never "lies in the range").
        assert_eq!(build(true, vec![receipt(DRAW_AT + 4, true)]).err(), Some("spot_draw_unread"));
        // A draw the title issued that wrote no packet, a draw the record never saw, and a pass with none: no join.
        assert_eq!(build(true, vec![receipt(DRAW_AT, false)]).err(), Some("spot_draw_unread"));
        assert_eq!(build(true, vec![receipt(DRAW_AT, true), receipt(DRAW_AT + 40, true)]).err(), Some("spot_draw_unread"));
        assert_eq!(build(true, Vec::new()).err(), Some("spot_draw_unread"));
    }

    fn table_words() -> [[u32; 4]; 11] { std::array::from_fn(|i| [i as u32, 0x10 + i as u32, 0x20, 0x30]) }

    #[test]
    fn a_kept_table_maps_to_a_reaching_stream_field() {
        let field = vertex_stream(table_words(), 0x6000_0000, 7, 3);
        assert_eq!(field, Field::Read {
            value: VertexStream { vsharp: table_words(), pointer: 0x6000_0000 }, class: Class::CardData,
            version: Version::Reaching { mapping: 3, generation: 7 },
        });
        // A birth stamp of 0 is no identity: never a field.
        assert!(matches!(vertex_stream(table_words(), 0x6000_0000, 0, 3),
            Field::Unreadable { field: "draw.stream", trace: crate::gpu::native_pass::game::TraceId { reason: "slot_binding_unproven", .. } }));
    }

    #[test]
    fn a_refused_table_refuses_by_its_own_name() {
        for why in [TableRefusal::StateUnread, TableRefusal::BindingUnproven, TableRefusal::AwaitingProof] {
            let refused = Refused { reason: SlotRefusal::StateUnread, field: "draw.stream" };
            let mut draw = receipt(DRAW_AT, true);
            draw.stream = Some(Err(why));
            assert!(matches!(stream_field(draw.stream.as_ref(), 3), Field::Unreadable { field: "draw.stream", trace } if trace.reason == why.name()));
            assert_eq!(lowering_name(refused, &draw), why.name());
        }
        // A retired or unbound table is slot_binding_unproven; the lowering's own reason is the table's.
        let mut draw = receipt(DRAW_AT, true);
        draw.stream = Some(Err(TableRefusal::BindingUnproven));
        assert_eq!(lowering_name(Refused { reason: SlotRefusal::StateUnread, field: "draw.stream" }, &draw), "slot_binding_unproven");
    }

    #[test]
    fn the_index_vsharp_is_a_proven_read_or_unreadable_by_name() {
        // Fix 13: slot 0 of the kept table, versioned by its birth stamp (the same read as the stream's).
        let words = table_words()[0];
        assert_eq!(vertex_index(words, 7, 3), Field::Read {
            value: words, class: Class::CardData, version: Version::Reaching { mapping: 3, generation: 7 },
        });
        assert!(matches!(vertex_index(words, 0, 3),
            Field::Unreadable { field: "draw.index", trace: crate::gpu::native_pass::game::TraceId { reason: "slot_binding_unproven", .. } }));
        // No table looked up: unreadable under its own name. The receipt's own `index` is never a proof.
        let mut draw = receipt(DRAW_AT, true);
        draw.index = Some(words);
        assert!(matches!(index_field(draw.stream.as_ref(), 3),
            Field::Unreadable { field: "draw.index", trace } if trace.reason == "index_vsharp_unproven"));
        // A refused table is the draw's refusal under the table's name.
        for why in [TableRefusal::StateUnread, TableRefusal::BindingUnproven, TableRefusal::AwaitingProof] {
            draw.stream = Some(Err(why));
            assert!(matches!(index_field(draw.stream.as_ref(), 3),
                Field::Unreadable { field: "draw.index", trace } if trace.reason == why.name()));
        }
    }

    #[test]
    fn the_refuse_all_resolver_refuses_every_call_by_name_and_places_nothing() {
        use crate::gpu::native_pass::direct::{derive::Index, plan::{Kind, LoweredResource}};
        let mut resolver = RefuseAllResolver;
        let unbuilt = Some(ResolveRefusal("slot_resolver_unbuilt"));
        assert_eq!(RESOLVER_UNBUILT, "slot_resolver_unbuilt");
        assert_eq!(resolver.index(Index { base: 0x4_0010_0000, width: 4, count: 256 }).err(), unbuilt);
        let resource = LoweredResource { kind: Kind::Buffer, resource: 0, binding: 1, info_dst: 0, written: false, global: Some(false),
            words: Box::new([]), descriptor: Box::new([]) };
        let spec = rdna::translate::ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        for pixel in [false, true] {
            assert_eq!(resolver.resource(&resource, &spec, pixel, &[0; 4]).err(), unbuilt);
        }
        assert!(resolver.finish().is_none(), "nothing was placed: no commit");
        assert_eq!(SlotRefusal::Resolver(RESOLVER_UNBUILT).name(), "slot_resolver_unbuilt");
    }

    #[test]
    fn nothing_else_changes_name_and_no_table_stays_state_unread() {
        let mut draw = receipt(DRAW_AT, true);
        draw.stream = Some(Err(TableRefusal::BindingUnproven));
        // Another field's refusal keeps its own name, even with a refused table.
        assert_eq!(lowering_name(Refused { reason: SlotRefusal::StateUnread, field: "draw.index" }, &draw), "slot_state_unread");
        assert_eq!(lowering_name(Refused { reason: SlotRefusal::IndexBounds, field: "draw.index" }, &draw), "slot_index_bounds");
        // A draw with no looked-up table: the stream field is slot_state_unread, as before.
        let none = receipt(DRAW_AT, true);
        assert!(matches!(stream_field(none.stream.as_ref(), 3), Field::Unreadable { trace, .. } if trace.reason == "slot_state_unread"));
        assert_eq!(lowering_name(Refused { reason: SlotRefusal::StateUnread, field: "draw.stream" }, &none), "slot_state_unread");
        // The build over a receipt with a refused table still goes on to the first missing fact (F5), by its own name.
        assert_eq!(build(true, vec![draw]).err(), Some("slot_state_unread"));
    }

    #[test]
    fn off_the_lowering_is_not_entered_and_an_untraced_value_is_never_a_default() {
        // Armed off: the lowering's own `slot_off` (after the join; nothing was read for it).
        assert_eq!(build(false, vec![receipt(DRAW_AT, true)]).err(), Some("slot_off"));
        // F5, F6, F7: the values with no traced source are unreadable fields, each with its own reason, never a value.
        let extent: Field<[u32; 2]> = unread("pass.extent", "render_extent_untraced");
        assert!(matches!(extent, Field::Unreadable { field: "pass.extent", .. }));
        assert!(matches!(extent, Field::Unreadable { trace: crate::gpu::native_pass::game::TraceId { reason: "render_extent_untraced", .. }, .. }));
    }
}
