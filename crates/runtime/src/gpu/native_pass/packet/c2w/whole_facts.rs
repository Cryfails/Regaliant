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
//! `rres_native_source_missing` at the bind (`close_resolver`: R-RES's resolver has no native source to answer the
//! index and the resources from, checked before the claim; the close re-checks every call) and the attachment, colour,
//! clear, boundary and HTILE proofs of the spot input (`Proved::Unproved`).
//! The bind evaluates each draw's guest words once and keeps them with what it read (`LiveDraw::words`); the close
//! settles those reads, resolves every draw's bindings in one walk and patches the info words (`resolve_slots`).
//! native: all values are guest words read once at the bind; the old core's registers only compare.
#![allow(dead_code)] // The live bind calls `LiveFacts::build`; the executor-side steps run only with a device.

use std::cell::{Cell, OnceCell, RefCell};
use std::sync::Arc;

use ash::vk;

use super::prepare::spot::{self as prep, PacketKind, Proved};
use super::span_own;
use super::whole::{self, DrawRegs, Facts, SlotClose};
use crate::gpu::exec::settled::SpanPacket;
use super::issues::{self, Observed, Sealed};
use super::targets::{TargetRefusal, Targets};
use super::whole_feed::{self, Credit};
use super::whole_inputs::{BindInputs, Check, DrawSite, Why};
use crate::gpu::desc::Tsharp;
use crate::gpu::exec::open_pass::ReadKey;
use crate::gpu::images::{self, DepthRegs, ImageKey, ProvenTarget};
use crate::gpu::native_pass::clip::stamp::reach::DrawKey;
use crate::gpu::native_pass::direct::{
    bindings::{Guest, GuestWords, PartWords, ReadLog},
    counts::C2Price,
    plan::{Kind, Lowered, LoweredResource},
    depth_slots::{self, CloseDraw, LiveStore, PassForms, Refused, SlotArgs, SlotBound, SlotColour, SlotDraw, SlotEpoch,
        SlotPair, SlotPass, SlotRefusal, SlotRun, SlotStore, SlotWords, Witness},
    record::{Class, Field, VertexStream, Version},
    ring::Uploaded,
    store_client::{SealedPair, SettleEpoch, SettleSource, Settled, SpanKind},
    walk::PartRecorder,
};
use crate::gpu::native_pass::rres_settle::HeldEpoch;
use crate::gpu::native_pass::packet::{
    depth_pass as dp,
    spot::{DepthBranch, DrawReceipt, PairSlice, SealWindow, SpotPassCapture},
};
use crate::gpu::native_pass::packet::keymap::{BindingsProof, IssueAttempt, Settlement};
use crate::gpu::native_pass::readers::{StreamTable, TableRefusal};
use crate::gpu::native_pass::{setters, sw_feed};

/// A build that refused after the bind credit was made: the credit is withdrawn by the refusal's name and 7B is told, before
/// the credit drops (its drop settles the registry's entry), so no credit leaves silently.
fn withdraw_unbuilt(credit: Option<&dyn Credit>, key: sw_feed::PassKey, why: &'static str) {
    if let Some(credit) = credit {
        credit.withdraw(why);
        sw_feed::retire_pass(key, Some(why));
    }
}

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

/// The console-reset evidence of a setter field (D101, owner ruling: a console reset default stands for a value the
/// game does not set, so the pass takes it as proven). Three things must hold: the setters census allows the field
/// (`console_reset_unproved`), a CLEAR_STATE is on every pass draw's context chain (`console_reset_uncleared`), and no
/// packet wrote the registers after it (`register_written`: `Record::cleared_unwritten`, per draw). CardData: the reset
/// stands.
fn reset_of(record: &dp::Record, epoch: u64, field: setters::Field, registers: &[u16], name: &'static str) -> Field<bool> {
    if setters::summary(true, epoch, true).allow(field).is_err() { return unread(name, "console_reset_unproved"); }
    if !record.cleared() { return unread(name, "console_reset_uncleared"); }
    if !registers.iter().all(|&r| record.cleared_unwritten(r)) { return unread(name, "register_written"); }
    card(true, record.mapping(), generation_of_root(record))
}

fn generation_of_root(record: &dp::Record) -> u64 {
    record.lifetimes().first().map_or(0, |life| record.generation(life.storage))
}

/// The render area from the proven depth target: the depth view's mip of the surface (the same expression the begin's
/// area uses). No target is unreadable under the target's own name.
fn extent_of(target: &Result<ProvenTarget, &'static str>, serial: u64) -> Field<[u32; 2]> {
    match target {
        Ok(target) => title([target.key.width.checked_shr(target.mip).unwrap_or(0).max(1), target.key.height.checked_shr(target.mip).unwrap_or(0).max(1)], serial),
        Err(why) => unread("pass.extent", why),
    }
}

/// Whether the capture's eight colour slots are all null: each `Emitted` with nothing selected (and its pairs read) is
/// null, any selected slot is not. A slot the capture did not see leaves it unread.
fn colours_of(capture: &SpotPassCapture) -> Field<bool> {
    use crate::gpu::native_pass::packet::spot::ColourBranch;
    let serial = capture.identity.bind_serial;
    let mut all_null = true;
    for slot in &capture.colours {
        match slot {
            Some(ColourBranch::Emitted { selected: 0, pairs: Some(_) }) => {}
            Some(ColourBranch::Emitted { selected, pairs: Some(_) }) if *selected != 0 => all_null = false,
            _ => return unread("pass.colours", "colour_slots_unread"),
        }
    }
    title(all_null, serial)
}

/// The pass-level state from the first draw's words, the proven target (the extent) and the capture's colour slots.
fn slot_pass(record: &dp::Record, ctx: &Context<'_>, capture: &SpotPassCapture, target: &Result<ProvenTarget, &'static str>) -> SlotPass {
    SlotPass {
        forms: forms_of(capture),
        extent: extent_of(target, capture.identity.bind_serial),
        colours_null: colours_of(capture),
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

/// The reason an unreadable field names, for the fields whose reason is the refusal's name (the target's, the colour
/// slots', the reset evidence's, the arguments').
fn trace_of<T>(field: &Field<T>) -> Option<&'static str> {
    match field {
        Field::Unreadable { trace, .. } => Some(trace.reason),
        Field::Read { .. } => None,
    }
}

/// The name of a pass-level refusal: an unreadable extent, colour or reset field is shown by its own reason (the
/// target's name, `colour_slots_unread`, `console_reset_*`, `register_written`); any other keeps the lowering's name.
fn pass_name(refused: Refused, pass: &SlotPass) -> &'static str {
    if refused.reason == SlotRefusal::StateUnread {
        let reason = match refused.field {
            "pass.extent" => trace_of(&pass.extent),
            "pass.colours" => trace_of(&pass.colours_null),
            "pass.sample_mask" => trace_of(&pass.sample_mask_reset),
            "pass.alpha_to_coverage" => trace_of(&pass.alpha_to_coverage_reset),
            _ => None,
        };
        if let Some(reason) = reason { return reason; }
    }
    refused.name()
}

/// The name of a draw-level refusal: an unreadable argument field is shown by its own reason (`num_instances_unread`,
/// `start_instance_*`, `base_vertex_unread`); the stream and the rest are `lowering_name`'s.
fn draw_name(refused: Refused, words: &SlotWords, receipt: &DrawReceipt) -> &'static str {
    if refused.reason == SlotRefusal::StateUnread && refused.field == "draw.args" {
        if let Some(reason) = trace_of(&words.args) { return reason; }
    }
    lowering_name(refused, receipt)
}

// ---------------------------------------------------------------------------------------------
// The close's facts the engine states (the clear's fills, the depth feed)

/// The record's clear and the capture's fills do not pair one to one.
const CLEAR_FILL_MISMATCH: &str = "clear_fill_mismatch";
/// A storage-view depth feed can exist (or the question could not be asked): its order against the pass is not proved.
const DEPTH_FEED_ORDER_UNPROVED: &str = "depth_feed_order_unproved";

/// The record's clear occurrences (`Record::clear`: one per emitted fill, each the fill's own packet) matched 1:1 with the
/// capture's fills, in order, by the packet each fill was returned at. A pass with a fill that has no occurrence, an
/// occurrence no fill made, or the same fills in another order, is `clear_fill_mismatch`: the fills the capture saw are
/// then not the clear the record walked. A pass with no emitted fill must have no occurrence and a no-op outcome.
fn clear_fills_match(capture: &SpotPassCapture, record: &dp::Record) -> Result<(), &'static str> {
    use crate::gpu::native_pass::packet::spot::{ClearOutcome, FillResult};
    let emitted: Vec<u64> = capture.clear.fills.iter()
        .filter_map(|fill| match fill.result { FillResult::Emitted { position, .. } => Some(position), _ => None }).collect();
    let recorded: Vec<u64> = record.clear().iter().map(|at| at.packet).collect();
    let paired = match capture.clear.outcome {
        Some(ClearOutcome::Fills) => !emitted.is_empty() && recorded == emitted,
        Some(ClearOutcome::NoOp) => emitted.is_empty() && recorded.is_empty(),
        _ => false,
    };
    if paired { Ok(()) } else { Err(CLEAR_FILL_MISMATCH) }
}

/// `feed_gen` from whether a storage-view depth feed can exist for the target (engine state, `images::depth_copies_possible`;
/// not a game value): none is Absent, one is never a generation made up for it but unproved by name. A question that could not
/// be asked (no target) is unproved too.
fn feed_of(possible: Option<bool>) -> Proved<u64> {
    match possible {
        Some(false) => Proved::Absent,
        _ => Proved::Unproved(DEPTH_FEED_ORDER_UNPROVED),
    }
}

/// The commit's re-check of an Absent feed: only a still false answer holds it.
fn feed_holds(possible: Option<bool>) -> Result<(), &'static str> {
    if possible == Some(false) { Ok(()) } else { Err(DEPTH_FEED_ORDER_UNPROVED) }
}

// ---------------------------------------------------------------------------------------------
// One draw

/// A tracked or SH record word of the draw, proven against the protected copy (None: nobody set it, or no proof).
fn proven_word(record: &dp::Record, word: Option<dp::Word>) -> Option<u32> {
    word.and_then(|word| span_own::proven(record, &word))
}

/// The program address a pair of SH words (`lo`, `hi`: dword offsets of SPI_SHADER_PGM_LO and _HI) hold: the 256-byte
/// shifted 40-bit address, from proven record words.
fn program_at(record: &dp::Record, draw: &dp::Draw, lo: u16) -> Option<u64> {
    let (lo, hi) = (proven_word(record, draw.sh_word(lo))?, proven_word(record, draw.sh_word(lo + 1))?);
    Some((u64::from(lo) | (u64::from(hi & 0xff) << 32)) << 8)
}

/// The pair the guard read from the encoder (`DrawReceipt::pair`) against the program words the draw's SH state holds:
/// the vertex header's entry is the program the ES/VS pgm words name, and so is the pixel header's for the pixel pgm
/// words. An unproven word is `pair_program_unproven`, a different program `pair_program_differs`.
fn pair_programs(record: &dp::Record, draw: &dp::Draw, pair: &SlotPair) -> Result<(), &'static str> {
    let vs = program_at(record, draw, dp::SH_VS_PGM).ok_or(PAIR_PROGRAM_UNPROVEN)?;
    if vs != pair.vs.entry { return Err(PAIR_PROGRAM_DIFFERS); }
    if let Some(ps) = pair.ps {
        let at = program_at(record, draw, dp::SH_PS_PGM).ok_or(PAIR_PROGRAM_UNPROVEN)?;
        if at != ps.entry { return Err(PAIR_PROGRAM_DIFFERS); }
    }
    Ok(())
}

/// The draw's PA_SC_WINDOW_OFFSET (0x080) is no proven word, or a proven nonzero one (the lowering adds no offset).
const WINDOW_OFFSET_UNPROVEN: &str = "window_offset_unproven";
const WINDOW_OFFSET_NONZERO: &str = "window_offset_nonzero";

/// An armed build that was given no source epoch (the backend has no settle source): the draws' reads could not be
/// ordered against anything, so nothing is read.
const EPOCH_UNOPENED: &str = "slot_epoch_unopened";

/// The epoch the backend took from its settle source before the build (`Backend::settle_open`), handed to
/// `SlotEpoch::open_armed` as the source of that one epoch. It takes no epoch of its own and settles nothing: only the
/// close's adapter, resumed with the source's epoch behind this stamp, can answer for it.
struct OpenedEpoch(SettleEpoch);

impl SettleSource for OpenedEpoch {
    fn settle_epoch(&mut self) -> SettleEpoch { self.0 }

    fn settled(&mut self, _: &ReadLog, _: SpanKind, _: &SettleEpoch) -> Settled { Settled::Unknown("epoch_unopened") }
}

/// The pass's `SlotEpoch` over the source epoch the backend held: `slot_off` unarmed, `slot_epoch_unopened` with none.
fn open_epoch(armed: bool, held: Option<HeldEpoch>) -> Result<(SlotEpoch, HeldEpoch), &'static str> {
    if !armed { return Err(Refused { reason: SlotRefusal::Off, field: "" }.name()); }
    let held = held.ok_or(EPOCH_UNOPENED)?;
    let epoch = SlotEpoch::open_armed(armed, &mut OpenedEpoch(held.stamp())).map_err(refused_name)?;
    Ok((epoch, held))
}

/// How a build's binds are ordered against the settle source.
enum Order {
    /// Every bind is stamped by an epoch opened over this source epoch before the first bind's read (`open_epoch`).
    Held(Option<HeldEpoch>),
    /// No epoch: the binds are unstamped and the close refuses them (`bind.epoch`). Only a test builds this way.
    #[cfg(test)]
    Unstamped,
}

const PAIR_PROGRAM_UNPROVEN: &str = "pair_program_unproven";
const PAIR_PROGRAM_DIFFERS: &str = "pair_program_differs";

/// The SH user words of the draw (the vertex GS_USER_DATA and the pixel PS_USER_DATA, k below 32), each a proven record
/// word. The field is unreadable when the record's root generation is 0 (no storage to version it under).
fn sh_field(record: &dp::Record, draw: &dp::Draw) -> Field<depth_slots::ShUser> {
    let generation = generation_of_root(record);
    if generation == 0 { return unread("draw.sh", "sh_generation_unread"); }
    let user = |base: u16| -> [Option<u32>; 32] {
        std::array::from_fn(|k| proven_word(record, draw.sh_word(base + k as u16)))
    };
    card(depth_slots::ShUser { words: [user(dp::SH_VS_USER), user(dp::SH_PS_USER)] }, record.mapping(), generation)
}

/// `draw.args`: NUM_INSTANCES, the start instance and the vertex offset. The start instance is 0 when the vertex header
/// names no location, else the proven SH word the location names; the vertex offset is the proven VGT_INDX_OFFSET word.
/// Each missing proof is its own reason; nothing defaults.
fn args_field(record: &dp::Record, draw: &dp::Draw, pair: &SlotPair, instances: Option<Field<u32>>) -> Field<SlotArgs> {
    let Some(Field::Read { value: instances, class, version }) = instances else {
        return unread("draw.args", "num_instances_unread");
    };
    let start_instance = match pair.vs.instance {
        None => return unread("draw.args", "start_instance_location_unread"),
        Some(0) => 0,
        Some(location) => {
            let Some(word) = u16::try_from(location).ok().and_then(|l| proven_word(record, draw.sh_word(l))) else {
                return unread("draw.args", "start_instance_unread");
            };
            word
        }
    };
    let Some(base_vertex) = proven_word(record, draw.tracked(dp::INDX_OFFSET)) else {
        return unread("draw.args", "base_vertex_unread");
    };
    Field::Read { value: SlotArgs { instances, start_instance, base_vertex: base_vertex as i32 }, class, version }
}

/// The words of one slot draw: the receipt's Title words, the record's CardData words. Nothing here defaults.
fn slot_words(record: &dp::Record, ctx: &Context<'_>, draw: &dp::Draw, receipt: &DrawReceipt, capture: &SpotPassCapture)
    -> Result<SlotWords, &'static str>
{
    let serial = receipt.serial;
    let words = record.draw_words(&draw.key).map_err(|_| unread_refusal("draw.range").name())?;
    // The title's draw record and the packet it wrote must agree: a draw whose range differs is vetoed.
    if receipt.draw_range != [words.offset.value, words.count.value] { return Err(unread_refusal("draw.range").name()); }
    let (vs, ps) = receipt.pair.ok_or_else(|| unread_refusal("pair").name())?;
    let slot_pair = SlotPair { vs, ps };
    pair_programs(record, draw, &slot_pair)?;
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
        // The instance count is the record's NUM_INSTANCES word, the start instance the proven SH word the vertex header's
        // instance location names (0: none), the vertex offset the proven VGT_INDX_OFFSET word.
        args: args_field(record, draw, &slot_pair, instances),
        root: receipt.root.map_or_else(|| unread("draw.root", "root_table_untraced"), |root| title(root, serial)),
        sh: sh_field(record, draw),
        raster_mode: ctx.one(0x205, "draw.raster_mode"),
        wireframe,
        poly: ctx.field([0x2df, 0x2e0, 0x2e1, 0x2e2, 0x2e3], "draw.poly"),
        colour,
        shader_control: ctx.one(0x203, "draw.shader_control"),
        pair: slot_pair,
    })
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
    /// The sealed pair of the draw's store entry as the bind's lookup found it (`Stored::sealed`): the key map's seal. The
    /// close looks the pair up again; what it finds is the pair the draw is recorded under, and the two are compared.
    sealed: SealedPair,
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
    /// The pass's settle epoch, taken before the first draw's bind read (`open_epoch`) and consumed by the close's settle
    /// (`close_draws_ordered`). None: the build was unstamped (a test's), so the close refuses.
    order: RefCell<Option<SlotEpoch>>,
    /// The source's own epoch behind `order`, given up once to the close's walk (`Facts::settle_held`).
    held: RefCell<Option<HeldEpoch>>,
    /// The T#s the resolve found, waiting for the commit.
    pending: RefCell<Vec<(Tsharp, u64)>>,
    /// The T#s the draws sample, filled after the commit (`slots_committed`).
    sampled: OnceCell<Vec<(Tsharp, u64)>>,
    part: RefCell<Option<Part>>,
    started: Cell<bool>,
    /// 7B's bind-time credit (`whole_feed::Credit`). It is kept alive until the recording batch's Submitted settle (its
    /// drop settles the registry's entry): `settlement` takes it out and hands it to the batch.
    credit: RefCell<Option<Box<dyn Credit>>>,
    /// Each draw's sealed pair as the close's lookup found it (`close_draws`): the pair the draw is recorded under.
    closed_pairs: RefCell<Vec<SealedPair>>,
    /// Each draw's key map seal and ticket, made before the draws are recorded (armed only: empty otherwise), or the name
    /// the draw could not be sealed under.
    seals: RefCell<Vec<Result<Sealed, &'static str>>>,
    /// Whether each draw was recorded into the held list (`append`'s answer, kept per draw).
    recorded: RefCell<Vec<bool>>,
    /// Whether any draw's pair binds an image or a sampler, read from the store's binding layout at the bind; Err: a layout
    /// that could not be read (`slot_layout_unread`).
    needs_source: Result<bool, &'static str>,
}

/// Whether the pair binds an image or a sampler: any resource of its vertex or pixel stage whose lowered kind or whose
/// store spec (`SlotStore::res_spec`, the translator's V#, T# or S# kind) is one. A spec the store cannot give is an
/// unread layout (`slot_layout_unread`): never assumed buffer-only.
fn binds_image_or_sampler(store: &impl SlotStore, handle: u16, lowered: &Lowered) -> Result<bool, &'static str> {
    let stages = std::iter::once((false, &lowered.vertex)).chain(lowered.pixel.as_ref().map(|(stage, _)| (true, stage)));
    any_image_or_sampler(stages.flat_map(|(pixel, stage)| stage.resources.iter().map(move |resource| (pixel, resource))),
        |pixel, id| store.res_spec(handle, pixel, id))
}

/// `binds_image_or_sampler` over the pair's (pixel stage, resource) rows and the store's spec of each.
fn any_image_or_sampler<'a>(
    resources: impl Iterator<Item = (bool, &'a LoweredResource)>, spec: impl Fn(bool, u16) -> Option<rdna::translate::ResSpec>,
) -> Result<bool, &'static str> {
    use rdna::translate::ResSpec;
    let mut binds = false;
    for (pixel, resource) in resources {
        let spec = spec(pixel, resource.resource).ok_or(whole::name::LAYOUT_UNREAD)?;
        binds |= matches!(resource.kind, Kind::Image | Kind::Sampler { .. }) || matches!(spec, ResSpec::Image { .. } | ResSpec::Sampler);
    }
    Ok(binds)
}

impl LiveFacts {
    /// Whether a storage-view depth feed can exist for the target now (the image cache's own answer, asked on the calling
    /// thread): None when the target is unproven, so no key can be asked about.
    fn feed_possible(&self) -> Option<bool> {
        self.target.as_ref().ok().map(|target| images::depth_copies_possible(&[target.key]))
    }

    /// Builds the facts at the bind: the seal's capture (looked up once, the census counts it), the record from
    /// `inputs`, then the lowering of every draw and the evaluation of its guest words. Nothing is resolved here: the
    /// bindings are the close's. A refusal names the first thing that is missing or does not hold.
    ///
    /// `held` is the settle source's epoch the backend took before this call (`Backend::settle_open`): the draws' words
    /// are read under it and the close answers for them against it. None refuses an armed build (`slot_epoch_unopened`).
    pub(in crate::gpu) fn live(win: &SealWindow, capture: Arc<SpotPassCapture>, inputs: BindInputs, held: Option<HeldEpoch>) -> Result<Self, &'static str> {
        // (The mapping generation before the reader's own: a move between them only makes the close refuse.)
        let map_gen = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        let mut guest = Guest::new();
        let built = Self::build_ordered(depth_slots::armed(), win, Arc::clone(&inputs.record), capture, &LiveStore, &mut guest, map_gen, Order::Held(held));
        // (A refused build drops the credit with the inputs, and the registry's entry goes with it: after the credit is
        // withdrawn and 7B told, by the refusal's name.)
        match built {
            Ok(mut facts) => { *facts.credit.get_mut() = inputs.credit; Ok(facts) }
            Err(why) => {
                withdraw_unbuilt(inputs.credit.as_deref(), sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial }, why);
                Err(why)
            }
        }
    }

    /// The build over an explicit record, store and guest words (a test's), with unstamped binds: its close refuses
    /// (`bind.epoch`). `map_gen` is the mapping generation the guest words are read under.
    #[cfg(test)]
    pub(in crate::gpu) fn build_over<S: SlotStore>(
        armed: bool, win: &SealWindow, record: Arc<dp::Record>, capture: Arc<SpotPassCapture>, store: &S,
        guest: &mut dyn GuestWords, map_gen: u64,
    ) -> Result<Self, &'static str> {
        Self::build_ordered(armed, win, record, capture, store, guest, map_gen, Order::Unstamped)
    }

    /// The build with its binds ordered by `order` (see `Order`): the epoch is opened after the pass's shape checks and
    /// before the first draw's bind, so no bind read can precede it.
    #[allow(clippy::too_many_arguments)]
    fn build_ordered<S: SlotStore>(
        armed: bool, win: &SealWindow, record: Arc<dp::Record>, capture: Arc<SpotPassCapture>, store: &S,
        guest: &mut dyn GuestWords, map_gen: u64, order: Order,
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

        // Everything below reads words only the armed native pass uses: off, the pass ends here with nothing read.
        if !armed { return Err(Refused { reason: SlotRefusal::Off, field: "" }.name()); }
        // F1: the depth target at every pass draw (each tracked word proven against the protected copy), the first draw's
        // refusal by its own name; F3: the window offset at every draw is a proven 0 (the lowering never adds it).
        let mut target = Err(whole::name::TARGET_UNPROVED);
        for (i, (draw, ctx)) in draws.iter().zip(&contexts).enumerate() {
            let at_draw = target_at_draw(&capture, &|register| {
                ctx.word(register).map(|w| w.0).or_else(|| proven_word(&record, draw.tracked(register)))
            });
            if i == 0 || target.is_ok() { target = at_draw; }
            match proven_word(&record, draw.tracked(dp::WINDOW_OFFSET)) {
                Some(0) => {}
                Some(_) => return Err(WINDOW_OFFSET_NONZERO),
                None => return Err(WINDOW_OFFSET_UNPROVEN),
            }
        }
        let unchecked = slot_pass(&record, first, &capture, &target);
        let pass = unchecked.check_armed(armed).map_err(|refused| pass_name(refused, &unchecked))?;
        let clear = capture.clear.outcome == Some(crate::gpu::native_pass::packet::spot::ClearOutcome::Fills) && !record.clear().is_empty();

        // The pass's epoch, before the first draw's bind (and so before any guest word of the pass is read).
        let (mut epoch, held) = match order {
            Order::Held(held) => { let (epoch, held) = open_epoch(armed, held)?; (Some(epoch), Some(held)) }
            #[cfg(test)]
            Order::Unstamped => (None, None),
        };
        let mut lowered = Vec::with_capacity(draws.len());
        let mut packed = Vec::new();
        let mut needs_source = Ok(false);
        for ((draw, receipt), ctx) in draws.iter().zip(&receipts).zip(&contexts) {
            let words = slot_words(&record, ctx, draw, receipt, &capture)?;
            let slot = SlotDraw::from_words_armed(armed, &pass, &words).map_err(|refused| draw_name(refused, &words, receipt))?;
            let stored = slot.lookup(store).map_err(refused_name)?;
            draw_write_proofs(&record, draw, stored.lowered)?;
            // (The first unread layout is the pass's; otherwise any draw that binds an image or a sampler.)
            needs_source = match (needs_source, binds_image_or_sampler(store, stored.handle, stored.lowered)) {
                (Err(why), _) | (_, Err(why)) => Err(why),
                (Ok(a), Ok(b)) => Ok(a || b),
            };
            // The draw's own words, kept to the close (the bind only evaluates and checks the shape).
            let mut kept = PartWords::default();
            let bound = match epoch.as_mut() {
                Some(epoch) => slot.bind_ordered(&stored, guest, &mut kept, &mut packed, epoch),
                None => slot.bind(&stored, guest, &mut kept, &mut packed),
            }.map_err(refused_name)?;
            let reads_unread = stored.lowered.pixel.as_ref().is_some_and(|(stage, _)| !stage.resources.is_empty());
            lowered.push(LiveDraw { packet: draw.key.packet, witness: slot.witness, draw: slot, handle: stored.handle, sealed: stored.sealed, words: kept,
                bound, run: RefCell::new(None), reads_unread });
        }
        Ok(Self {
            key: sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial },
            capture, record, target, clear, draws: lowered, packed, map_gen, resolved: OnceCell::new(),
            order: RefCell::new(epoch), held: RefCell::new(held),
            pending: RefCell::new(Vec::new()), sampled: OnceCell::new(), part: RefCell::new(None), started: Cell::new(false),
            credit: RefCell::new(None), closed_pairs: RefCell::new(Vec::new()), seals: RefCell::new(Vec::new()),
            recorded: RefCell::new(Vec::new()), needs_source,
        })
    }
}

/// The proofs at the bind that one draw writes nothing its listed write set does not name (CHECK-C2W-DRAWWRITES): the
/// shaders store to no memory (the store scan covers the vertex and pixel stages: `shader_write_unknown`), streamout and
/// the extra stages are off at this very draw (F2: `slot_streamout_unproven`, `own_streamout`, `own_stages`, each proven from
/// the record's protected words, as the close proves them for the span), and CB_COLOR_CONTROL's MODE is normal or
/// disabled (F3: a fast-clear eliminate, resolve or decompress writes colour surfaces with no blend or mask state; an
/// unset or unproven word refuses too). The colour and blend words themselves are the lowering's (`slot_colour_write`).
fn draw_write_proofs(record: &dp::Record, draw: &dp::Draw, lowered: &Lowered) -> Result<(), &'static str> {
    if !lowered.scans_prove_no_memory_stores() { return Err(super::writes::Refusal::ShaderWriteUnknown.name()); }
    span_own::member_off(span_own::member_proof(record, draw))?;
    let mode = draw.colour_control().as_ref().ok().and_then(|word| span_own::proven(record, word)).map(|word| (word >> 4) & 7);
    if !matches!(mode, Some(0 | 1)) { return Err(SlotRefusal::ColourWrite.name()); }
    Ok(())
}

/// The same producer pass: the identity the seal looked up and the one the record was built over.
fn same_pass(a: &SpotPassCapture, b: &SpotPassCapture) -> bool {
    a.identity.epoch == b.identity.epoch && a.identity.producer == b.identity.producer && a.identity.bind_serial == b.identity.bind_serial
        && a.identity.cb == b.identity.cb && a.identity.mapping == b.identity.mapping
}

// The target proof (`target_from`, `target_at_draw`): The depth target from the capture's depth pair table (the title's own words, as `exec::draw::depth_surface` reads
// them from the CP), cross-checked with the record's DB_Z_INFO and DB_STENCIL_INFO words. The image cache's key is the
// surface's own (an aliased image would fail the claim by name). The view is `images::checked_attachment_view_key`
// (mip and layer in range, or `backing_view_unknown`). The planes are `images::depth_planes` over the pair table's
// words and, on the Owner branch only, the owner record's dims `[depth_extent, layers, mips]` (`BindTargets.dims`),
// its cube bit (type byte, low two bits 1: slices are 6 x layers) and `stencil_present`; off the Owner branch a
// null-template pair proves no allocation, so none is given and the slices are unproven. A plane refusal is the
// target's, by its own name (`plane_*`, `stencil_plane_unproven`, `htile_extent_unproven`).

/// The capture's depth pair table and whether it is the Owner branch's; no table is `depth_target_unproved`.
fn depth_slice(capture: &SpotPassCapture) -> Result<(&PairSlice, bool), &'static str> {
    match capture.depth.as_ref() {
        Some(DepthBranch::Owner { depth: Some(slice), .. }) => Ok((slice, true)),
        Some(DepthBranch::NullTemplate { depth: Some(slice) }) => Ok((slice, false)),
        _ => Err(whole::name::TARGET_UNPROVED),
    }
}

/// F1: the depth target at one draw. Every register the target proof takes from the title's depth table
/// (`dp::TARGET_REGS`: the bases, size, view and HTILE words as well as 0x010 and 0x011) must stand, in the record's state
/// at this draw, at the table's own value; a register missing from the table is `depth_target_unproved`, one unset or
/// different at the draw is `depth_target_differs`. A word moved after the table's load (a SET_CONTEXT_REG or a second pair
/// load) would put the draw's writes on planes the list does not name; with every word compared there is no such draw.
fn target_at_draw(capture: &SpotPassCapture, word: &dyn Fn(u16) -> Option<u32>) -> Result<ProvenTarget, &'static str> {
    let (slice, _) = depth_slice(capture)?;
    let table = |tag: u16| slice.pairs.iter().find(|p| p[0] == u32::from(tag)).map(|p| p[1]);
    if dp::TARGET_REGS.iter().any(|&tag| table(tag).is_none()) { return Err(whole::name::TARGET_UNPROVED); }
    if dp::TARGET_REGS.iter().any(|&tag| word(tag) != table(tag)) { return Err(whole::name::TARGET_DIFFERS); }
    target_from(capture, word)
}

/// The writes of one draw (round 9, `Producers::draw_writes`): the target's depth, stencil and HTILE planes
/// (`close_resolver::write_set`, over `images::depth_planes`), each a `dp::Write` at this occurrence in the accepted
/// entry's queue and submission. A plane listed with its write off is a superset: it can only add a veto (a write over
/// the record's protected words), never hide one. Colour, shader stores, streamout and the extra stages are proven off per
/// draw at the build (`draw_write_proofs`), not listed. A dispatch keeps the veto an unwired producer gave
/// (`clip_stamp_writes_unknown`). A draw before the viewport bind is no pass draw (`draw_writes_outside_pass`: its
/// table is not the capture's). An unproven target or write set is refused under its own name.
pub(super) fn draw_writes(at: dp::Occurrence, site: &DrawSite<'_>) -> Check<Vec<dp::Write>> {
    if site.dispatch { return Err(dp::Refusal::WritesUnknown.into()); }
    if !site.in_pass { return Err(Why::Named(whole::name::DRAW_OUTSIDE)); }
    let target = target_at_draw(site.capture, site.word).map_err(Why::Named)?;
    plane_writes(&target, at, site.accepted).map_err(Why::Named)
}

/// The target's write set as `dp::Write`s of the draw `at` in the accepted entry's own queue and submission (the
/// in-window shape `Builder::writes` holds a draw's evidence to). A plane with no range, a zero length or a range past the
/// end of the address space is no proven set: `slot_write_set_unproven`.
fn plane_writes(target: &ProvenTarget, at: dp::Occurrence, accepted: dp::Accepted) -> Result<Vec<dp::Write>, &'static str> {
    super::close_resolver::write_set(target)?.into_iter().map(|(base, len)| {
        let end = base.checked_add(len).filter(|_| len != 0).ok_or(super::close_resolver::WRITE_SET_UNPROVEN)?;
        Ok(dp::Write { at: Some(at), queue: accepted.queue, submission: accepted.submission, range: base..end,
            complete_through: accepted.submission })
    }).collect()
}

/// `target_of` over the record's word of a register (None: nobody set it), so a test needs no record.
fn target_from(capture: &SpotPassCapture, word: &dyn Fn(u16) -> Option<u32>) -> Result<ProvenTarget, &'static str> {
    let (slice, owner) = depth_slice(capture)?;
    let reg = |tag: u32| slice.pairs.iter().find(|p| p[0] == tag).map(|p| p[1]);
    let get = |tag: u32| reg(tag).ok_or(whole::name::TARGET_UNPROVED);
    let (zinfo, sinfo) = (get(0x10)?, get(0x11)?);
    if word(0x010) != Some(zinfo) || word(0x011) != Some(sinfo) {
        return Err(whole::name::TARGET_DIFFERS);
    }
    let format = match (zinfo & 3, sinfo & 1) {
        (1, 0) => vk::Format::D16_UNORM,
        (3, 0) => vk::Format::D32_SFLOAT,
        (_, 1) => vk::Format::D32_SFLOAT_S8_UINT,
        _ => return Err(whole::name::TARGET_UNPROVED),
    };
    let regs = DepthRegs {
        z_info: zinfo, stencil_info: sinfo,
        z_read: [get(0x12)?, get(0x1a)?], z_write: [get(0x14)?, get(0x1c)?],
        stencil_read: [get(0x13)?, get(0x1b)?], stencil_write: [get(0x15)?, get(0x1d)?],
        size_xy: get(0x07)?, view: get(0x02)?,
        htile_base: [get(0x05)?, get(0x1e)?], htile_surface: get(0x2af)?,
        owner_dims: if owner { capture.targets.as_ref().map(|t| t.dims) } else { None },
        owner_cube: owner.then(|| capture.bind.owners[8].kind & 3 == 1),
        owner_stencil: owner.then(|| capture.bind.owners[8].stencil_present),
    };
    let (size, view) = (regs.size_xy, regs.view);
    let slice_first = (view & 0x7ff) | (((view >> 11) & 3) << 11);
    let slice_last = ((view >> 13) & 0x7ff) | (((view >> 30) & 3) << 11);
    let (mip, layer) = ((view >> 26) & 0xf, slice_first);
    let base = (u64::from(regs.z_read[0]) << 8) | ((u64::from(regs.z_read[1]) & 0xff) << 40);
    let key = ImageKey { base, format, width: (size & 0x3fff) + 1, height: ((size >> 16) & 0x3fff) + 1,
        layers: slice_last.max(slice_first) + 1, levels: ((zinfo >> 16) & 0xf) + 1, ty3d: false, cube: false };
    let view_key = images::checked_attachment_view_key(&key, format, mip, layer).map_err(|why| why.name())?;
    let planes = images::depth_planes(&key, &regs).map_err(|why| why.name())?;
    Ok(ProvenTarget { key, view_key, mip, layer, planes: Some(planes) })
}

/// The code hash of the registered program at `entry`, as the Spot capture tool reads it (`spot_code_hash`). Kept per
/// (entry, registration): a registration never changes its code. A failed read is not kept.
fn program_code_hash(entry: u64) -> Option<u64> {
    static KEPT: parking_lot::Mutex<std::collections::BTreeMap<(u64, u64), u64>> = parking_lot::Mutex::new(std::collections::BTreeMap::new());
    const KEEP: usize = 256;
    let registration = crate::hle::libs::agc::shader_registration(entry)?;
    if let Some(&hash) = KEPT.lock().get(&(entry, registration)) { return Some(hash); }
    let hash = crate::gpu::shaders::spot_code_hash(entry, registration)?;
    let mut kept = KEPT.lock();
    if kept.len() < KEEP { kept.insert((entry, registration), hash); }
    Some(hash)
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
        // The clear: the fills the capture saw are the record's clear occurrences, one to one (the FillPos of the executed
        // clear come from them; an unpaired fill leaves the clear unproved by this name, not by `clear_unproved`).
        clear_fills_match(&self.capture, &self.record)?;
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
            feed_gen: feed_of(self.feed_possible()),
            guest_writes: Proved::Yes(&[]),
        })
    }

    fn lowered_witness(&self, ordinal: u32) -> Option<Vec<(u16, u32)>> {
        self.draws.get(ordinal as usize).map(|d| d.witness.words().to_vec())
    }

    fn feed_still_absent(&self) -> Result<(), &'static str> { feed_holds(self.feed_possible()) }

    fn shader_pairs(&self) -> Vec<Option<(u64, Option<u64>)>> {
        // The pair headers were proven against the draw's SH program words at the bind (`pair_programs`) and sealed
        // unchanged by the store; the hash is the Spot capture tool's own read (`spot_code_hash`) of each program.
        self.draws.iter().map(|d| {
            let vs = program_code_hash(d.draw.pair.vs.entry)?;
            let ps = match d.draw.pair.ps { Some(ps) => Some(program_code_hash(ps.entry)?), None => None };
            Some((vs, ps))
        }).collect()
    }

    fn needs_native_source(&self) -> Result<bool, &'static str> { self.needs_source }

    fn sgpr_need(&self) -> usize { 4 * self.packed.len() }

    /// The block with the info words patched: empty until the close's resolve made it (nothing stages the bind's).
    fn sgpr_words(&self) -> &[u32] { self.resolved.get().map_or(&[], Vec::as_slice) }

    fn sampled(&self) -> &[(Tsharp, u64)] { self.sampled.get().map_or(&[], Vec::as_slice) }

    fn settle_held(&self) -> Option<HeldEpoch> { self.held.borrow_mut().take() }

    /// The close's resolve: the draws' kept reads settled first (the mapping must be the one they were read under),
    /// then every draw resolved in packet order into its run, the info words patched into a copy of the bind's block.
    /// A refusal is the lowering's or the resolver's own name; the runs and the block are made only if all hold.
    fn resolve_slots(&self, close: SlotClose<'_>) -> Result<(), &'static str> {
        let SlotClose { resolver, settle, guest, store, map_gen, written } = close;
        if map_gen != self.map_gen { return Err(SlotRefusal::WordsUnsettled.name()); }
        if self.resolved.get().is_some() { return Err(whole::name::UNSUPPRESSIBLE); }
        // The epoch the binds were stamped under, spent here: a pass with none (an unstamped build, or one already closed)
        // settles nothing and resolves nothing.
        let epoch = self.order.borrow_mut().take().ok_or(SlotRefusal::WordsUnsettled.name())?;
        let items: Vec<CloseDraw<'_>> = self.draws.iter()
            .map(|d| CloseDraw { draw: &d.draw, bound: &d.bound, words: &d.words, handle: d.handle }).collect();
        let mut packed = self.packed.clone();
        let (runs, sampled, pairs) = depth_slots::close_draws_ordered(&items, store, resolver, settle, guest, &mut packed, written, epoch)
            .map_err(refused_name)?;
        for (draw, run) in self.draws.iter().zip(runs) { *draw.run.borrow_mut() = Some(run); }
        // (The pairs the close's lookups found: the pairs the runs are recorded under.)
        *self.closed_pairs.borrow_mut() = pairs;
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
        // Kept per draw: the key map publishes a draw's record only if it was recorded (a draw that was not has no seal to
        // confirm, and its attempt refuses `issue_facts_unproven`).
        let mut kept = self.recorded.borrow_mut();
        if kept.len() < self.draws.len() { kept.resize(self.draws.len(), false); }
        if let Some(flag) = kept.get_mut(ordinal as usize) { *flag = recorded; }
        // The position is the executor's (`Backend::draw_end`), which the close substitutes.
        prep::DrawPos { batch: 0, uses: 0 }
    }

    fn pair_copy(&self, at: u64) -> Option<(u64, Vec<u32>, u32)> {
        let (index, block) = self.record.blocks().iter().enumerate().find(|(_, b)| b.command.packet == at)?;
        let pairs = self.record.pairs(index)?;
        Some((block.table, pairs.iter().flatten().copied().collect(), block.header[0]))
    }

    fn pair_check(&self, at: u64, live: &[u32]) -> Result<(), &'static str> {
        let index = self.record.blocks().iter().position(|b| b.command.packet == at).ok_or(dp::Refusal::PairWindow.name())?;
        self.record.pair_live(index, live).map_err(dp::Refusal::name)
    }

    fn span_gate(&self) -> Result<(), &'static str> { span_own::gate(&self.record) }

    fn own_span(&self, span: &[SpanPacket]) -> Result<span_own::OwnSpan, &'static str> {
        // A fill's write set is the write facts of its own dispatch, every range inside the target's planes (read only for
        // a listed fill).
        span_own::own_span(&self.record, span, &|key| span_own::fill_writes_live(key, &super::close_resolver::write_set(&self.target?)?))
    }

    fn key(&self) -> sw_feed::PassKey { self.key }

    fn seal_issues(&self) {
        let epoch = self.key.epoch;
        // Armed only: the key map's window and the stamp's epoch are the pass's. Off, no seal, no ticket, no vec.
        let armed = crate::gpu::native_pass::packet::keymap::armed() && crate::gpu::native_pass::clip::stamp::epoch() == epoch;
        if !armed { return; }
        // (The seal's pair is the bind's lookup, `LiveDraw::sealed`. The close's lookup, which is what the draw is recorded
        // under, is compared with it when the attempt is confirmed.)
        let seals = self.record.pass_draws().zip(&self.draws).enumerate().map(|(i, (draw, live))| {
            let (bindings, targets) = self.issue_inputs(i, live, draw)?;
            issues::seal_draw(armed, epoch, draw.key, live.sealed, bindings, targets)
        }).collect();
        *self.seals.borrow_mut() = seals;
    }

    fn settlement(&self, draws: &[DrawRegs], committed: bool, map_gen: u64) -> Option<Box<dyn Settlement>> {
        let attempts = self.issue_attempts(draws);
        let credit = self.credit.borrow_mut().take();
        // Each draw's clip bits as the record holds them, in packet order (the order the draws were lowered in): what the
        // credit's `at` is compared with at the settle.
        let wanted: Vec<(u64, whole_feed::WantedBits)> = if credit.is_some() {
            self.record.pass_draws()
                .map(|draw| (draw.key.packet, draw.clip.map(|word| ((word.value >> 26) & 3) as u8).map_err(dp::Refusal::name)))
                .collect()
        } else { Vec::new() };
        issues::PassIssues::boxed(self.key, attempts, credit, committed, map_gen, wanted)
    }

    fn withdraw(&self, why: &'static str) {
        if let Some(credit) = &*self.credit.borrow() { credit.withdraw(why); }
    }

    fn precheck(&self, at: u64, map_gen: u64) -> Result<(), &'static str> {
        match &*self.credit.borrow() { Some(credit) => credit.precheck(at, map_gen), None => Ok(()) }
    }
}

impl LiveFacts {
    /// The bindings and the targets of draw `i` as the pass proves them, for the key map's seal and, again, for its
    /// witness. The bindings are this draw's own slice of the final SGPR block (the draws' blocks follow each other, so a
    /// draw's words end where the next draw's begin) with the sealed bind identity. The targets are `Targets::spot` over
    /// the proven target's planes, the draw's CB_TARGET_MASK and its streamout and stage words.
    fn issue_inputs(&self, i: usize, live: &LiveDraw, draw: &dp::Draw) -> Result<(BindingsProof, Targets), &'static str> {
        let unproven = crate::gpu::native_pass::packet::keymap::KmRefusal::IssueFactsUnproven.name();
        let resolved = self.resolved.get().ok_or(unproven)?;
        let first = live.bound.first_word().ok_or(unproven)?;
        let end = self.draws.get(i + 1).map_or(Some(resolved.len()), |next| next.bound.first_word()).ok_or(unproven)?;
        let words = resolved.get(first..end).filter(|words| !words.is_empty()).ok_or(unproven)?;
        let bindings = BindingsProof {
            producer: self.key.producer, encoder: u64::from(live.sealed.handle), serial: self.key.bind_serial, words: Arc::from(words),
        };
        Ok((bindings, self.draw_targets(draw)?))
    }

    fn draw_targets(&self, draw: &dp::Draw) -> Result<Targets, &'static str> {
        let target = self.target?;
        let context = Context { record: &self.record, words: self.record.draw_context(&draw.key).map_err(dp::Refusal::name)? };
        let colour_mask = context.word(0x08e).map(|(mask, _)| mask);
        Targets::spot(target.planes, colour_mask, span_own::member_off(span_own::member_proof(&self.record, draw))).map_err(TargetRefusal::name)
    }

    /// Every draw's attempt, after the pass published: the seal compared with what the CP and the close saw. A draw whose
    /// seal refused has no attempt (it is counted by its name); a draw the CP could not place, the store could not date or
    /// the held list did not record has an attempt that carries its refusal.
    fn issue_attempts(&self, draws: &[DrawRegs]) -> Vec<IssueAttempt<Targets>> {
        let seals = std::mem::take(&mut *self.seals.borrow_mut());
        if seals.is_empty() { return Vec::new(); }
        let epoch = crate::gpu::native_pass::clip::stamp::epoch();
        let (pairs, recorded) = (self.closed_pairs.borrow(), self.recorded.borrow());
        let mut attempts = Vec::with_capacity(seals.len());
        let sealed = seals.iter().filter(|seal| seal.is_ok()).count() as u64;
        for (i, (seal, (draw, live))) in seals.into_iter().zip(self.record.pass_draws().zip(&self.draws)).enumerate() {
            let one = match seal {
                Ok(one) => one,
                Err(why) => { issues::count_seal_refused(why); continue; }
            };
            let (Some(regs), Some(issued_pair)) = (draws.get(i), pairs.get(i)) else { issues::count_seal_refused("issue_facts_unproven"); continue; };
            let witness = self.issue_inputs(i, live, draw);
            let check = |targets: &Targets| self.draw_targets(draw).as_ref() == Ok(targets);
            let seen = Observed {
                epoch, at: regs.at, ordinal: draw.key.ordinal, place: regs.place, cp_ps_word: regs.word(0x203), issued_pair: *issued_pair,
                recorded: recorded.get(i).copied().unwrap_or(false), bindings: witness.map(|(bindings, _)| bindings).ok(),
                check_targets: &check,
            };
            attempts.push(issues::confirm_draw(one, &seen, issues::STORE));
        }
        issues::count_attempts(sealed, attempts.len() as u64);
        attempts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::whole_inputs::tests as fx;
    use crate::gpu::native_pass::packet::spot::DrawReceipt;

    fn receipt(packet: u64, emitted: bool) -> DrawReceipt {
        DrawReceipt { serial: 1, slot: 1, packet, emitted, row: 0, part: 0, technique: 0, row_flags: 0, encoder_flags: 0,
            primitive: 4, draw_range: [0, 3], root: None, index: None, stream: None, pair: None, header_at: None }
    }

    /// The pass's one draw packet (after the 16-byte pair header).
    const DRAW_AT: u64 = fx::ROOT + 16;

    /// The fixture's pair table with PA_SC_WINDOW_OFFSET (0x080) proven zero (a pair word of the protected table).
    fn offset_pairs(offset: u32) -> Vec<[u32; 2]> { [fx::pairs(), atlas_pairs(), vec![[0x080, offset]]].concat() }

    fn build(armed: bool, draws: Vec<DrawReceipt>) -> Result<LiveFacts, &'static str> { build_with(armed, draws, &offset_pairs(0)) }

    /// The build over a pass whose pair table is `pairs` (the fixture's, the atlas's depth table, then the window offset)
    /// and whose capture holds the atlas's depth table: the target is proven, so the first fact still missing is another.
    fn build_with(armed: bool, draws: Vec<DrawReceipt>, pairs: &[[u32; 2]]) -> Result<LiveFacts, &'static str> {
        let memory = fx::Memory::with_root(pairs, &fx::DRAW);
        let inputs = fx::walk(&fx::proved(), &memory, fx::MAP_GEN).expect("the proved pass walks");
        let mut guest = Guest::new();
        let mut capture = Arc::try_unwrap(fx::capture_with(draws)).ok().expect("one owner");
        depth_over(&mut capture, true, Some([1, 80, 1]), atlas_pairs());
        LiveFacts::build_over(armed, &fx::window(), Arc::clone(&inputs.record), Arc::new(capture), &LiveStore, &mut guest, 1)
    }

    fn resource(id: u16, kind: Kind) -> LoweredResource {
        LoweredResource { kind, resource: id, binding: u32::from(id), info_dst: 0, written: false, global: None,
            words: Box::new([]), descriptor: Box::new([]) }
    }

    #[test]
    fn the_pass_binds_an_image_or_a_sampler_only_if_the_stores_layout_says_so_and_an_unread_layout_refuses_by_name() {
        use rdna::translate::{ImageDim, NumClass, ResSpec};
        let buffer = ResSpec::Buffer { format: 4, dst_sel: 0xfac };
        let rows = [(false, resource(0, Kind::Buffer)), (true, resource(1, Kind::Buffer))];
        let go = |rows: &[(bool, LoweredResource)], spec: &dyn Fn(bool, u16) -> Option<ResSpec>|
            any_image_or_sampler(rows.iter().map(|(pixel, resource)| (*pixel, resource)), spec);
        // Buffers only (or no resource at all): no image or sampler, the native source is not asked for.
        assert_eq!(go(&rows, &|_, _| Some(buffer)), Ok(false));
        assert_eq!(go(&[], &|_, _| None), Ok(false));
        // A sampler or an image, by the store's spec or by the lowered kind: the pass binds one.
        assert_eq!(go(&rows, &|pixel, _| Some(if pixel { ResSpec::Sampler } else { buffer })), Ok(true));
        let image = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        assert_eq!(go(&rows, &|pixel, _| Some(if pixel { image } else { buffer })), Ok(true));
        assert_eq!(go(&[(true, resource(0, Kind::Sampler { compare: false }))], &|_, _| Some(buffer)), Ok(true));
        // A spec the store cannot give: the layout is unread, never assumed buffer-only (even when a sampler was seen).
        assert_eq!(go(&rows, &|pixel, _| (!pixel).then_some(buffer)), Err("slot_layout_unread"));
        assert_eq!(go(&rows, &|_, _| None), Err("slot_layout_unread"));
    }

    #[test]
    fn the_join_is_by_equal_packet_address_or_the_pass_refuses_spot_draw_unread() {
        // A receipt at the draw's own address joins: the pass goes on (the fixture's window offset is a proven zero, and its
        // depth table gives the extent) to the first fact the receipts and the record cannot yet give, the capture's colour
        // slots, and refuses by that field's own name.
        assert_eq!(build(true, vec![receipt(DRAW_AT, true)]).err(), Some("colour_slots_unread"));
        // A receipt near the packet, not at it, is not a join (equality, never "lies in the range").
        assert_eq!(build(true, vec![receipt(DRAW_AT + 4, true)]).err(), Some("spot_draw_unread"));
        // A draw the title issued that wrote no packet, a draw the record never saw, and a pass with none: no join.
        assert_eq!(build(true, vec![receipt(DRAW_AT, false)]).err(), Some("spot_draw_unread"));
        assert_eq!(build(true, vec![receipt(DRAW_AT, true), receipt(DRAW_AT + 40, true)]).err(), Some("spot_draw_unread"));
        assert_eq!(build(true, Vec::new()).err(), Some("spot_draw_unread"));
    }

    #[test]
    fn a_window_offset_that_is_not_a_proven_zero_refuses_by_name_and_a_proven_zero_goes_on() {
        let go = |pairs: &[[u32; 2]]| build_with(true, vec![receipt(DRAW_AT, true)], pairs).err();
        // A proven zero (a pair word of the protected table) is no refusal of its own: the build goes on to the next fact.
        assert_eq!(go(&offset_pairs(0)), Some("colour_slots_unread"));
        // Any other proven value: the slot lowering takes no offset.
        for offset in [1, 0x0001_0000, 0x7fff_7fff] {
            assert_eq!(go(&offset_pairs(offset)), Some("window_offset_nonzero"), "{offset:#x}");
        }
        // Nobody set it in the record: unproven, never a zero made up for it.
        let unset = [fx::pairs(), atlas_pairs()].concat();
        assert_eq!(go(&unset), Some("window_offset_unproven"));
        // Off, none of it is read: the lowering's own `slot_off`.
        assert_eq!(build_with(false, vec![receipt(DRAW_AT, true)], &unset).err(), Some("slot_off"));
    }

    #[test]
    fn the_records_clear_pairs_one_to_one_with_the_captures_fills_or_refuses_clear_fill_mismatch() {
        let none = spot_fixture(SpotShape::default());
        let one = spot_fixture(SpotShape { fill: true, ..Default::default() });
        let shifted = spot_fixture(SpotShape { fill: true, set_regs: &[[0x205, 0]], ..Default::default() });
        let paired = |capture: &SpotFixture, record: &SpotFixture| clear_fills_match(capture.record.capture(), &record.record);
        // Nothing to pair, or the same fill on both sides: nothing changes.
        assert_eq!(paired(&none, &none), Ok(()));
        assert_eq!(paired(&one, &one), Ok(()));
        // A fill the capture saw with no occurrence in the record, an occurrence no fill made, and a fill returned at another
        // packet than the occurrence: none is a clear.
        assert_eq!(paired(&one, &none), Err("clear_fill_mismatch"));
        assert_eq!(paired(&none, &one), Err("clear_fill_mismatch"));
        assert_eq!(paired(&one, &shifted), Err("clear_fill_mismatch"));
        assert_eq!(paired(&shifted, &one), Err("clear_fill_mismatch"));
    }

    #[test]
    fn a_depth_feed_is_absent_only_while_none_can_exist_and_never_a_generation() {
        // No feed can exist: absent. One can: unproved by name, never a made-up generation. The question not asked (no
        // target): unproved too.
        assert_eq!(feed_of(Some(false)), Proved::Absent);
        assert_eq!(feed_of(Some(true)), Proved::Unproved("depth_feed_order_unproved"));
        assert_eq!(feed_of(None), Proved::Unproved("depth_feed_order_unproved"));
        // The commit asks again: only a still-false answer holds.
        assert_eq!(feed_holds(Some(false)), Ok(()));
        assert_eq!(feed_holds(Some(true)), Err("depth_feed_order_unproved"));
        assert_eq!(feed_holds(None), Err("depth_feed_order_unproved"));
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
    fn a_resolver_refusal_is_reported_by_the_resolvers_own_name() {
        // R-RES's names pass through the shim (`close_resolver`) as the lowering's `SlotRefusal::Resolver`.
        for name in ["rres_native_source_missing", "rres_index_width", "slot_placement_walk_unwired"] {
            assert_eq!(SlotRefusal::Resolver(name).name(), name);
        }
    }

    // ----- the depth target (`target_from`) -----

    const ATLAS_Z: u64 = 0x1_0000_0000;
    const ATLAS_HTILE: u64 = 0x8_0000_0000;

    fn pair(a: u64) -> [u32; 2] { [(a >> 8) as u32, (a >> 40) as u32] }

    /// The depth pair table of the title's shadow atlas (D32, SW_MODE 24, 1024x1024, 80 slices, 1 mip, HTILE on).
    fn atlas_pairs() -> Vec<[u32; 2]> {
        let (z, h) = (pair(ATLAS_Z), pair(ATLAS_HTILE));
        vec![[0x10, 0x2000_0183], [0x11, 0], [0x12, z[0]], [0x1a, z[1]], [0x14, z[0]], [0x1c, z[1]], [0x13, 0], [0x1b, 0],
            [0x15, 0], [0x1d, 0], [0x07, 1023 | (1023 << 16)], [0x02, 79 << 13], [0x05, h[0]], [0x1e, h[1]], [0x2af, 0x0004_0000]]
    }

    /// A capture whose depth branch is `owner` (the Owner branch with the owner record's dims, or the null template),
    /// over `pairs`.
    fn depth_capture(owner: bool, dims: Option<[u32; 3]>, pairs: Vec<[u32; 2]>) -> SpotPassCapture {
        let mut capture = Arc::try_unwrap(fx::capture()).ok().expect("one owner");
        depth_over(&mut capture, owner, dims, pairs);
        capture
    }

    /// `capture` with its depth branch (and the owner record's dims) set.
    fn depth_over(capture: &mut SpotPassCapture, owner: bool, dims: Option<[u32; 3]>, pairs: Vec<[u32; 2]>) {
        use crate::gpu::native_pass::packet::{BindTargets, spot::PairSlice};
        let slice = PairSlice { caller: 0, source: 0, block: 0, data_cb: 0, data_bounds: [0; 3], arena: 0, table_at_append: 0,
            header_at_append: [0; 4], capacity: 0, remaining: 0, front_cursor: 0, first_pair: 0, position: 0, pairs: pairs.into() };
        capture.depth = Some(if owner { DepthBranch::Owner { depth: Some(slice), companion: None } } else { DepthBranch::NullTemplate { depth: Some(slice) } });
        capture.targets = dims.map(|dims| Arc::new(BindTargets { bases: [0; 3], dims, info: [0x10, 0, 0x11, 0], registers: None }));
    }

    fn words_of(pairs: &[[u32; 2]]) -> impl Fn(u16) -> Option<u32> + '_ {
        move |register| pairs.iter().find(|p| p[0] == u32::from(register)).map(|p| p[1])
    }

    fn target(capture: &SpotPassCapture) -> Result<ProvenTarget, &'static str> {
        let pairs = atlas_pairs();
        target_from(capture, &words_of(&pairs))
    }

    #[test]
    fn the_target_takes_the_checked_view_and_the_checked_planes_from_the_owner_record() {
        let t = target(&depth_capture(true, Some([1, 80, 1]), atlas_pairs())).expect("the atlas is proven");
        assert_eq!((t.key.base, t.key.layers, t.key.levels, t.mip, t.layer), (ATLAS_Z, 80, 1, 0, 0));
        // The view is the one rule the backing claim holds a target to (`checked_attachment_view_key`).
        assert_eq!(t.view_key, images::checked_attachment_view_key(&t.key, t.key.format, 0, 0).unwrap());
        let planes = t.planes.expect("the planes are checked, not None");
        assert_eq!(planes.depth, images::Plane::Range { base: ATLAS_Z, len: 80 * (4 << 20) });
        assert_eq!((planes.stencil, planes.htile), (images::Plane::Absent, images::Plane::Range { base: ATLAS_HTILE, len: 80 * 65536 }));
    }

    #[test]
    fn each_refusal_of_the_target_is_given_by_its_own_name() {
        let tweak = |change: &dyn Fn(&mut Vec<[u32; 2]>)| {
            let mut pairs = atlas_pairs();
            change(&mut pairs);
            // (The record's words are the table's own, so the cross-check holds and the planes are what refuse.)
            target_from(&depth_capture(true, Some([1, 80, 1]), pairs.clone()), &words_of(&pairs)).err()
        };
        let set = |pairs: &mut Vec<[u32; 2]>, tag: u32, value: u32| pairs.iter_mut().find(|p| p[0] == tag).unwrap()[1] = value;
        // The mip past the chain: the view key's refusal.
        assert_eq!(tweak(&|p| set(p, 0x02, (79 << 13) | (1 << 26))), Some("backing_view_unknown"));
        // HTILE on a shape that was not measured, a base off the block, a split base, an unknown swizzle: the plane's name.
        assert_eq!(tweak(&|p| set(p, 0x2af, 0)), Some("htile_extent_unproven"));
        assert_eq!(tweak(&|p| set(p, 0x12, pair(ATLAS_Z + 0x100)[0])), Some("plane_base_split"));
        assert_eq!(tweak(&|p| { set(p, 0x12, pair(ATLAS_Z + 0x100)[0]); set(p, 0x14, pair(ATLAS_Z + 0x100)[0]); }), Some("plane_base_unaligned"));
        assert_eq!(tweak(&|p| set(p, 0x10, 0x2000_0183 & !(31 << 4) | (25 << 4))), Some("plane_swizzle_unknown"));
        // The words and the record's disagree: the target's own name.
        let mut other = atlas_pairs();
        other.iter_mut().find(|p| p[0] == 0x10).unwrap()[1] ^= 1 << 12;
        assert_eq!(target_from(&depth_capture(true, Some([1, 80, 1]), atlas_pairs()), &words_of(&other)).err(), Some("depth_target_differs"));
        // No depth table at all.
        assert_eq!(target(&Arc::try_unwrap(fx::capture()).ok().unwrap()).err(), Some("depth_target_unproved"));
    }

    #[test]
    fn the_owner_record_fields_reach_the_planes_and_are_none_off_the_owner_branch() {
        let atlas = atlas_pairs();
        // No owner dims: the slices are not proved.
        assert_eq!(target(&depth_capture(true, None, atlas.clone())).err(), Some("plane_slices_unproven"));
        // A dims word that is not the atlas's: slices unproven (3 layers where the view reaches slice 79).
        assert_eq!(target(&depth_capture(true, Some([1, 3, 1]), atlas.clone())).err(), Some("plane_slices_unproven"));
        assert_eq!(target(&depth_capture(true, Some([2, 80, 1]), atlas.clone())).err(), Some("plane_slices_unproven"));
        // The cube bit (type byte, low two bits 1) multiplies the slices by 6, so the atlas's HTILE shape no longer holds.
        let mut cube = depth_capture(true, Some([1, 80, 1]), atlas.clone());
        cube.bind.owners[8].kind = 1;
        assert_eq!(target(&cube).err(), Some("htile_extent_unproven"));
        // A type byte of a layered 2D owner (|8) is not a cube.
        let mut layered = depth_capture(true, Some([1, 80, 1]), atlas.clone());
        layered.bind.owners[8].kind = 8;
        assert!(target(&layered).is_ok());
        // The owner's stencil_present must agree with STENCIL FORMAT.
        let mut stencil = depth_capture(true, Some([1, 80, 1]), atlas.clone());
        stencil.bind.owners[8].stencil_present = 1;
        assert_eq!(target(&stencil).err(), Some("stencil_plane_unproven"));
        // Off the Owner branch (a null-template pair is no proof of the allocation): no owner fact, none given.
        assert_eq!(target(&depth_capture(false, Some([1, 80, 1]), atlas)).err(), Some("stencil_plane_unproven"));
    }

    // ----- round 9: a draw's writes (`draw_writes`), F1 to F3 of CHECK-C2W-DRAWWRITES -----

    use crate::gpu::native_pass::direct::plan::{LoweredStage, SgprIface};
    use crate::gpu::native_pass::direct::store::kinds::{self, StoreKinds};
    use crate::gpu::native_pass::packet::depth_pass::tests::{SpotFixture, SpotShape, spot_fixture};
    use crate::hle::libs::{agc::pm4_hdr, agc_cmd::op};

    fn atlas_capture() -> Arc<SpotPassCapture> { Arc::new(depth_capture(true, Some([1, 80, 1]), atlas_pairs())) }

    /// The pass's pair table: the fixture's seven pairs (viewport and clip), then the atlas's depth table.
    fn root_pairs() -> Vec<[u32; 2]> { [fx::pairs(), atlas_pairs()].concat() }

    fn set(register: u32, value: u32) -> Vec<u32> { vec![pm4_hdr(op::SET_CONTEXT_REG, 2, false), register, value] }

    fn draw() -> Vec<u32> { fx::DRAW.to_vec() }

    /// The prewalk over the real `draw_writes`, prior writes proven (so a clean record is clean), the load of `pairs`, then `rest`.
    fn drawn(capture: Arc<SpotPassCapture>, pairs: &[[u32; 2]], rest: &[u32]) -> Result<BindInputs, &'static str> {
        fx::walk_over(&fx::Proved { draws: true, ..fx::proved() }, &fx::Memory::with_root(pairs, rest), &fx::window_over(rest.len()), capture)
    }

    fn occurrence() -> dp::Occurrence {
        dp::Occurrence { ordinal: 1, buffer: 0, packet: fx::ROOT + 16, callers: [0; crate::gpu::native_pass::clip::stamp::reach::PATH], depth: 0 }
    }

    fn site<'a>(capture: &'a SpotPassCapture, word: &'a dyn Fn(u16) -> Option<u32>) -> DrawSite<'a> {
        DrawSite { accepted: fx::ACCEPTED, capture, dispatch: false, in_pass: true, word }
    }

    #[test]
    fn a_proven_draw_lists_the_targets_planes_and_a_clean_record_holds_them_as_its_writes() {
        let inputs = drawn(atlas_capture(), &root_pairs(), &draw()).expect("the atlas draw walks");
        let record = &inputs.record;
        // Prior writes are proven here, so the record is clean: the draw's own list is the only write evidence.
        assert_eq!(record.terminal_veto(), Ok(()));
        let item = record.pass_draws().next().expect("one pass draw");
        assert_eq!(item.veto, Ok(()));
        let ranges: Vec<_> = record.writes().iter().map(|write| write.range.clone()).collect();
        assert_eq!(ranges, [ATLAS_Z..ATLAS_Z + 80 * (4 << 20), ATLAS_HTILE..ATLAS_HTILE + 80 * 65536]);
        for write in record.writes() {
            assert_eq!((write.at, write.queue, write.submission, write.complete_through),
                (Some(item.at), fx::ACCEPTED.queue, fx::ACCEPTED.submission, fx::ACCEPTED.submission));
        }
        // The same list straight from the producer: the planes of `write_set`, at this occurrence.
        let pairs = atlas_pairs();
        let word = words_of(&pairs);
        let capture = atlas_capture();
        let writes = draw_writes(occurrence(), &site(&capture, &word)).ok().expect("proven");
        assert_eq!(writes.iter().map(|write| write.range.clone()).collect::<Vec<_>>(), ranges);
        assert!(writes.iter().all(|write| write.at == Some(occurrence())));
    }

    #[test]
    fn f1_every_register_the_target_proof_reads_is_compared_at_the_draw() {
        let pairs = root_pairs();
        assert!(drawn(atlas_capture(), &pairs, &draw()).is_ok(), "control: nothing moved");
        for &tag in &dp::TARGET_REGS {
            let current = atlas_pairs().iter().find(|p| p[0] == u32::from(tag)).unwrap()[1];
            // A SET_CONTEXT_REG after the table's load moves the word the draw sees: the planes the list names are not
            // the ones the draw writes.
            let moved = [set(u32::from(tag), current ^ 1), draw()].concat();
            assert_eq!(drawn(atlas_capture(), &pairs, &moved).err(), Some("depth_target_differs"), "{tag:#x}");
            // The same value again, and a register that is none of the target's, change nothing.
            let same = [set(u32::from(tag), current), set(0x205, 5), draw()].concat();
            assert!(drawn(atlas_capture(), &pairs, &same).is_ok(), "{tag:#x}");
        }
        // The Z write base alone (0x014): the depth plane is written elsewhere.
        let moved = [set(0x014, pair(ATLAS_Z + 0x1000)[0]), draw()].concat();
        assert_eq!(drawn(atlas_capture(), &pairs, &moved).err(), Some("depth_target_differs"));
        // A word nobody set (the record has no 0x2af) is not the table's: differs, never a default.
        let unset: Vec<[u32; 2]> = [fx::pairs(), atlas_pairs().into_iter().filter(|p| p[0] != 0x2af).collect()].concat();
        assert_eq!(drawn(atlas_capture(), &unset, &draw()).err(), Some("depth_target_differs"));
        // A register the title's table lacks cannot be compared: unproved.
        let lacking = Arc::new(depth_capture(true, Some([1, 80, 1]), atlas_pairs().into_iter().filter(|p| p[0] != 0x1d).collect()));
        assert_eq!(drawn(lacking, &pairs, &draw()).err(), Some("depth_target_unproved"));
    }

    #[test]
    fn each_refusal_of_a_draws_writes_is_given_by_its_own_name_and_a_named_one_aborts_the_walk() {
        let pairs = root_pairs();
        // No depth table in the capture: unproved, at the draw (the walk stops there, not at the close).
        assert_eq!(drawn(fx::capture(), &pairs, &draw()).err(), Some("depth_target_unproved"));
        // The planes' own names, with the record's words the table's own.
        let both = |tag: u32, value: u32| {
            let change = |mut pairs: Vec<[u32; 2]>| { pairs.iter_mut().find(|p| p[0] == tag).unwrap()[1] = value; pairs };
            drawn(Arc::new(depth_capture(true, Some([1, 80, 1]), change(atlas_pairs()))), &[fx::pairs(), change(atlas_pairs())].concat(), &draw()).err()
        };
        assert_eq!(both(0x2af, 0), Some("htile_extent_unproven"));
        assert_eq!(both(0x02, (79 << 13) | (1 << 26)), Some("backing_view_unknown"));
        assert_eq!(both(0x12, pair(ATLAS_Z + 0x100)[0]), Some("plane_base_split"));
        // A draw before the viewport bind is no pass draw: its table is not the capture's.
        let early = SealWindow { bind: fx::ROOT + 28, close: fx::ROOT + 40, ..fx::window() };
        let memory = fx::Memory::with_root(&pairs, &[draw(), draw()].concat());
        let producers = fx::Proved { draws: true, ..fx::proved() };
        assert_eq!(fx::walk_over(&producers, &memory, &early, atlas_capture()).err(), Some("draw_writes_outside_pass"));
        assert_eq!(whole::name::DRAW_OUTSIDE, "draw_writes_outside_pass");
        let capture = atlas_capture();
        let word = words_of(&[]);
        let outside = DrawSite { in_pass: false, ..site(&capture, &word) };
        assert_eq!(draw_writes(occurrence(), &outside).err(), Some(Why::Named("draw_writes_outside_pass")));
        // A dispatch keeps the veto an unwired producer gave (its write facts are round 10's), and the walk goes on.
        let dispatch = [pm4_hdr(op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0];
        let walked = drawn(atlas_capture(), &pairs, &[&dispatch[..], &draw()].concat()).expect("a vetoed record still walks");
        assert_eq!(walked.record.terminal_veto().map_err(dp::Refusal::name), Err("clip_stamp_writes_unknown"));
        let dispatched = DrawSite { dispatch: true, ..site(&capture, &word) };
        assert_eq!(draw_writes(occurrence(), &dispatched).err(), Some(Why::Dp(dp::Refusal::WritesUnknown)));
        // An unread word at the draw: differs.
        assert_eq!(draw_writes(occurrence(), &site(&capture, &word)).err(), Some(Why::Named("depth_target_differs")));
    }

    #[test]
    fn a_write_set_that_is_not_proven_is_slot_write_set_unproven() {
        let proven = target(&depth_capture(true, Some([1, 80, 1]), atlas_pairs())).expect("the atlas is proven");
        let planes = proven.planes.expect("planes");
        let at = occurrence();
        assert_eq!(plane_writes(&proven, at, fx::ACCEPTED).map(|writes| writes.len()), Ok(2));
        let with = |planes: Option<images::CheckedPlanes>| plane_writes(&ProvenTarget { planes, ..proven }, at, fx::ACCEPTED).err();
        assert_eq!(with(None), Some("slot_write_set_unproven"));
        assert_eq!(with(Some(images::CheckedPlanes { depth: images::Plane::Absent, ..planes })), Some("slot_write_set_unproven"));
        assert_eq!(with(Some(images::CheckedPlanes { depth: images::Plane::Range { base: ATLAS_Z, len: 0 }, ..planes })), Some("slot_write_set_unproven"));
        assert_eq!(with(Some(images::CheckedPlanes { htile: images::Plane::Range { base: ATLAS_HTILE, len: 0 }, ..planes })), Some("slot_write_set_unproven"));
        assert_eq!(with(Some(images::CheckedPlanes { depth: images::Plane::Range { base: u64::MAX - 7, len: 64 }, ..planes })), Some("slot_write_set_unproven"));
    }

    fn stage(stores: Option<StoreKinds>) -> LoweredStage {
        LoweredStage { code_hash: 1, dwords: 0, iface: SgprIface::Push { pc: 0 }, sgpr_binding: 0, user_count: 0, user_mask: 0, words: Box::new([]),
            pointers: Box::new([]), resources: Box::new([]), descriptors: 0, write_slots: Some(0), bound_slots: Some(0),
            base_instance: None, stores, sgpr_words: Box::new([]), reads: 0 }
    }

    fn lowered(vertex: Option<u32>, pixel: Option<Option<u32>>) -> Lowered {
        Lowered { vertex: stage(vertex.map(StoreKinds)), pixel: pixel.map(|stores| (stage(stores.map(StoreKinds)), 0)),
            writes_resource: false, writes: None }
    }

    const OFF: [[u32; 2]; 4] = [[0x2e5, 0], [0x2e6, 0], [0x290, 0], [0x2d5, 0]];

    /// The proofs of the first draw of a pass whose SET_CONTEXT_REG packets are `OFF`, then `sets`.
    fn proofs(sets: &[[u32; 2]], pairs: &[[u32; 2]], lowered: &Lowered) -> Result<(), &'static str> {
        let all: Vec<[u32; 2]> = [&OFF[..], sets].concat();
        let f = spot_fixture(SpotShape { set_regs: &all, pair_regs: pairs, ..Default::default() });
        draw_write_proofs(&f.record, f.record.pass_draws().next().unwrap(), lowered)
    }

    #[test]
    fn the_draws_own_proofs_cover_stores_streamout_stages_and_the_colour_mode() {
        let clean = lowered(Some(0), None);
        // A proven draw: no stores (an export-only pixel stage stores nothing), streamout and stages off, MODE normal or off.
        assert_eq!(proofs(&[[0x202, 0x10]], &[], &clean), Ok(()));
        assert_eq!(proofs(&[[0x202, 0x00]], &[], &clean), Ok(()));
        assert_eq!(proofs(&[[0x202, 0x10 | 1 << 3 | 0xcc << 16]], &[], &lowered(Some(kinds::EXPORT), Some(Some(kinds::EXPORT)))), Ok(()));
        // The stores come first, by 7B's name: a buffer store, an unknown store, a store record that is missing.
        for bad in [lowered(Some(0), Some(Some(kinds::BUFFER_STORE))), lowered(Some(kinds::UNKNOWN), None), lowered(None, None),
            lowered(Some(0), Some(None)), lowered(Some(kinds::GLOBAL_VADDR), None)] {
            assert_eq!(proofs(&[[0x202, 0x10]], &[], &bad), Err("shader_write_unknown"));
        }
        // F2: streamout and the extra stages, at this very draw (the last word wins: a later set of 0x2e5 turns it on).
        assert_eq!(proofs(&[[0x202, 0x10], [0x2e5, 1]], &[], &clean), Err("own_streamout"));
        assert_eq!(proofs(&[[0x202, 0x10], [0x2e6, 1]], &[], &clean), Err("own_streamout"));
        assert_eq!(proofs(&[[0x202, 0x10], [0x290, 1]], &[], &clean), Err("own_stages"));
        assert_eq!(proofs(&[[0x202, 0x10], [0x2d5, 1 << 22]], &[], &clean), Err("own_stages"));
        assert_eq!(proofs(&[[0x202, 0x10], [0x2d5, 1 << 23]], &[], &clean), Ok(()), "the one allowed bit");
        // A register nobody set is not proven off: the same name the close gives.
        let unset = spot_fixture(SpotShape { set_regs: &[[0x2e5, 0], [0x202, 0x10]], ..Default::default() });
        assert_eq!(draw_write_proofs(&unset.record, unset.record.pass_draws().next().unwrap(), &clean), Err("slot_streamout_unproven"));
        // F3: any mode but normal or disabled writes colour surfaces with no blend or mask state to prove. An unset word
        // refuses too (strict).
        for mode in 2..8u32 {
            assert_eq!(proofs(&[[0x202, mode << 4]], &[], &clean), Err("slot_colour_write"), "mode {mode}");
        }
        assert_eq!(proofs(&[], &[], &clean), Err("slot_colour_write"));
        // A pair load that sets the word is as good as a packet (a word of the protected table).
        assert_eq!(proofs(&[], &[[0x202, 0x10]], &clean), Ok(()));
        assert_eq!(proofs(&[], &[[0x202, 0x30]], &clean), Err("slot_colour_write"));
        // Each draw is judged by what it saw: the second draw's own 0x202 turns the mode to a resolve.
        let two = spot_fixture(SpotShape { set_regs: &[[0x2e5, 0], [0x2e6, 0], [0x290, 0], [0x2d5, 0], [0x202, 0x10]],
            second: Some(&[[0x202, 0x30]]), ..Default::default() });
        let results: Vec<_> = two.record.pass_draws().map(|item| draw_write_proofs(&two.record, item, &clean)).collect();
        assert_eq!(results, [Ok(()), Err("slot_colour_write")]);
        assert_eq!(SlotRefusal::ColourWrite.name(), "slot_colour_write");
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
        // The build over a receipt with a refused table still goes on to the first missing fact (the colour slots), by its own name.
        assert_eq!(build(true, vec![draw]).err(), Some("colour_slots_unread"));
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

    /// What a credit was asked, in order, with its drop.
    struct Watched(Arc<parking_lot::Mutex<Vec<String>>>);

    impl Credit for Watched {
        fn at(&self, _: u64, _: u64) -> Result<u8, &'static str> { Ok(0) }
        fn precheck(&self, _: u64, _: u64) -> Result<(), &'static str> { Ok(()) }
        fn commit(&self) -> bool { true }
        fn withdraw(&self, why: &'static str) { self.0.lock().push(format!("withdraw:{why}")); }
    }

    impl Drop for Watched {
        fn drop(&mut self) { self.0.lock().push("drop".into()); }
    }

    #[test]
    fn a_build_that_refuses_after_the_credit_exists_withdraws_it_and_retires_the_pass_before_the_credit_drops() {
        use crate::gpu::native_pass::sw_feed::Call;
        let events = Arc::new(parking_lot::Mutex::new(Vec::new()));
        let memory = fx::Memory::new();
        let mut inputs = fx::walk(&fx::proved(), &memory, fx::MAP_GEN).expect("the proved pass walks");
        inputs.credit = Some(Box::new(Watched(Arc::clone(&events))));
        let win = fx::window();
        let key = sw_feed::PassKey { epoch: win.epoch, producer: win.producer, bind_serial: win.bind_serial };
        let _ = sw_feed::log::take();
        // A receipt near the packet, not at it: the build refuses by `spot_draw_unread`.
        let refused = LiveFacts::live(&win, fx::capture_with(vec![receipt(DRAW_AT + 4, true)]), inputs, None).err();
        assert_eq!(refused, Some("spot_draw_unread"));
        assert_eq!(*events.lock(), ["withdraw:spot_draw_unread", "drop"]);
        assert_eq!(sw_feed::log::take(), [Call::Retire(key, Some("spot_draw_unread"))]);
        // A pass with no credit (the key map off): nothing is told.
        let mut inputs = fx::walk(&fx::proved(), &memory, fx::MAP_GEN).expect("the proved pass walks");
        inputs.credit = None;
        assert_eq!(LiveFacts::live(&win, fx::capture_with(vec![receipt(DRAW_AT + 4, true)]), inputs, None).err(), Some("spot_draw_unread"));
        assert_eq!(sw_feed::log::take(), Vec::<Call>::new());
    }

    // ----- the pass's settle epoch (taken before the first bind, spent by the close) -----

    /// A source epoch held under a stamp, as `Backend::settle_open` hands it out (test: none behind the stamp).
    fn held(stamp: u64) -> HeldEpoch { HeldEpoch::bare(SettleEpoch::new(stamp)) }

    #[test]
    fn the_epoch_is_opened_over_the_held_source_epoch_and_an_unarmed_or_unheld_build_opens_none() {
        // Held: the epoch is opened and the source epoch rides along with the same stamp.
        let (epoch, kept) = open_epoch(true, Some(held(7))).ok().expect("opened");
        assert_eq!(epoch.binds(), 0);
        assert_eq!(kept.stamp(), SettleEpoch::new(7));
        // The opener hands out the held stamp and proves nothing itself.
        let mut opened = OpenedEpoch(SettleEpoch::new(7));
        assert_eq!(opened.settle_epoch(), SettleEpoch::new(7));
        assert_eq!(opened.settled(&ReadLog::default(), SpanKind::Point, &SettleEpoch::new(7)), Settled::Unknown("epoch_unopened"));
        // No source epoch (the backend has none): refused by name, never a default stamp.
        assert_eq!(open_epoch(true, None).err(), Some("slot_epoch_unopened"));
        // Unarmed: `slot_off` first, whether or not an epoch was held.
        assert_eq!(open_epoch(false, Some(held(7))).err(), Some("slot_off"));
        assert_eq!(open_epoch(false, None).err(), Some("slot_off"));
    }

    #[test]
    fn a_build_with_a_held_epoch_goes_on_past_it_and_one_without_refuses_before_any_bind() {
        let go = |order: Order| {
            let memory = fx::Memory::with_root(&offset_pairs(0), &fx::DRAW);
            let inputs = fx::walk(&fx::proved(), &memory, fx::MAP_GEN).expect("the proved pass walks");
            let mut guest = Guest::new();
            let mut capture = Arc::try_unwrap(fx::capture_with(vec![receipt(DRAW_AT, true)])).ok().expect("one owner");
            depth_over(&mut capture, true, Some([1, 80, 1]), atlas_pairs());
            LiveFacts::build_ordered(true, &fx::window(), Arc::clone(&inputs.record), Arc::new(capture), &LiveStore, &mut guest, 1, order).err()
        };
        // Shape checks refuse first, exactly as before: the epoch is opened only for a pass that reaches its binds.
        assert_eq!(go(Order::Held(None)), Some("colour_slots_unread"));
        assert_eq!(go(Order::Held(Some(held(3)))), Some("colour_slots_unread"));
        assert_eq!(go(Order::Unstamped), Some("colour_slots_unread"));
    }
}
