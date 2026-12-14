//! The native reader: walks one game queue's command buffers.
//!
//! Copied from the old command processor's decode core (`Cp::run_body`, `packet`, `packet_body`,
//! `set_range`, `load_pairs`, `private`; cp.rs:10040-12785) and stripped of everything that ran on
//! the old executor or planned parallel runs: the parallel-run planner, the scout, held runs and
//! stretches past a wait, core2, the whole Spot pass, the frame and native-pass hooks, the copy
//! cache and fe2 calls, captures and census counters. What is kept is the walk itself: packet
//! headers, the payload fetch, indirect-buffer chains and nesting, the register file, and the packet
//! semantics. Draws and dispatches are decoded and counted (by form), not run, and their indirect
//! arguments are not read (the GPU writes them, and no GPU work runs: no unproven read).

use super::compute::{At, ComputeBook, DispatchPacket, GuestRange, ProgramRegistry, Verdict, refusal};

mod extent;
pub(crate) mod fixtrreadb;
use fixtrreadb::Guard as ReaderGuard;
mod packet_opcode;
mod packet_seal;
pub(in crate::gpu) mod ownership;
use packet_seal::{PacketPolicy, evaluate};
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, On as SealOn, Run as SealRun};
#[cfg(test)]
pub(crate) mod fixtrreada;
use extent::{PacketExtent, packet_extent};
use super::effects::{Host, LabelBook, addr64, compare};
use super::pm4_min;
use super::regs::{REG_VGT_INDEX_TYPE, Regs, Space, regdisp};
use super::savefmt::{CpuVer, DataBase, IndirectSeed, RegSeed};
use super::submit::{Spine, Stop};
use super::trace::TraceWriter;
use super::{Counts, FlipSink, NO_DETAIL, Skips, name};
use super::images::NoDiag;
use super::issue::allwhy::ReplayDiagnostics;
use super::issue::allwhy::what_if::Policy as WhatIfPolicy;
use super::issue::allwhy::what_if::{Outcome as WhatIfOutcome, wiftrans::Check as TranslationCheck, wiftrans_stage as sites};
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

/// Command buffers up to this size are copied when the walk starts (as the hardware's prefetch
/// would have fetched them); larger ones are read as they execute (titles patch large frame
/// buffers until the GPU reaches the patched packets).
pub const FETCH_DWORDS: u32 = 512;
/// Payload dwords of each packet of a larger buffer copied when the walk reaches the packet.
pub const PACKET_FETCH: usize = 32;
/// Indirect-buffer nesting limit.
const MAX_DEPTH: u32 = 8;

/// The private BRANCH's compare function value that PAL's `ME_WAIT_REG_MEM_function_enum` (0 to 6) does not define. The detail is the value.
const BRANCH_FUNCTION_UNDEFINED: u32 = 7;
/// A BRANCH compare function no source defines (`branch_function_unmodelled:7`).
const BRANCH_FUNCTION_UNMODELLED: &str = "branch_function_unmodelled:";
/// A DMA_DATA with `sas` set and a `src_sel` of 1 (gds); the detail is the `src_sel` (`dma_data_src_sel_sas_unmodelled:1`).
const DMA_DATA_SRC_SEL_SAS_UNMODELLED: &str = "dma_data_src_sel_sas_unmodelled:";

// AMD PAL gfx9_plus_merged_pm4_it_opcodes.h.
const LOAD_UCONFIG_REG_INDEX: u32 = 0x64;
const REGISTER_LOAD_UNPROVEN: &str = "load_register_run_read_unproved";
const REGISTER_LOAD_UNREADABLE: &str = "load_register_run_unreadable";

/// The save hole kind of a page the CPU rewrote while the frame's submissions were read (`save.rs`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";
/// The page of `cpuv-<i>.bin`.
const CPU_PAGE: u64 = 4096;

/// The pages the CPU rewrote during a saved frame, as each submission saw them (`cpuv-<i>.bin`; the save tool keeps, per page,
/// the bytes of every submission that read it). The command processor of the real machine reads a register table, a copy source
/// or a branch word when its packet runs, so it reads the page as the CPU had written it by then; the save's blocks hold the
/// page as its first reader saw it. A reader that has these takes such a word from the version of the submission it is in (the
/// numbering of `issue::arena::submission_map`), as the capture's walk (`storecap::PageSwap`) and the stage decode
/// (`guest.rs`) read the same pages. Only a page whose one save hole is `cpu_rewrote_between_reads` is read this way (the
/// gate of both); a submission no version covers reads the frame-start bytes, as they do.
pub struct CpuPages {
    vers: Arc<Vec<CpuVer>>,
    pages: HashSet<u64>,
    subs: HashMap<(u32, u64), u32>,
}

/// The event types of an EVENT_WRITE that count or dump the samples that pass the depth and stencil tests (occlusion) or the pixel pipe's
/// statistics, which the replay does not model: a GPU occlusion query (`VK_QUERY_TYPE_OCCLUSION`) copied into the game's layout is what a
/// native engine does for them, and it is not built. PAL `VGT_EVENT_TYPE` (`gfx9_plus_merged_enum.h`): `ZPASS_DONE__GFX10` 0x15 (this
/// console's GPU is gfx10), `PIXEL_PIPE_STAT_CONTROL` 0x38, `PIXEL_PIPE_STAT_DUMP` 0x39, `PIXEL_PIPE_STAT_RESET` 0x3a.
#[inline(always)]
fn occlusion_event<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, event_type: u32) -> bool {
    match event_type {
        0x15 | 0x38 | 0x39 | 0x3a => rdna::decide!(P, evaluation, "translation.reader.packet.event_occlusion.yes", true),
        _ => rdna::decide!(P, evaluation, "translation.reader.packet.event_occlusion.no", false),
    }
}

/// PAL `VGT_EVENT_TYPE` `SAMPLE_PIPELINESTAT` (0x1e): it writes the pipeline statistics counters (the input assembler's vertex and
/// primitive counts, the invocation counts) to memory; they are not modelled, so the event is named, not counted silently.
const EVENT_SAMPLE_PIPELINESTAT: u32 = 0x1e;

/// PAL `VGT_EVENT_TYPE` `SAMPLE_STREAMOUTSTATS1`, `2`, `3` (0x01 to 0x03) and `SAMPLE_STREAMOUTSTATS` (0x20): each writes the streamout
/// counters to memory; the streamout stage is not modelled, so the event is named, not counted silently.
#[inline(always)]
fn streamout_stat_event<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, event_type: u32) -> bool {
    match event_type {
        0x01..=0x03 | 0x20 => rdna::decide!(P, evaluation, "translation.reader.packet.event_streamout.yes", true),
        _ => rdna::decide!(P, evaluation, "translation.reader.packet.event_streamout.no", false),
    }
}

/// The event index (PAL `PM4_ME_EVENT_WRITE` ordinal2 `event_index`, bits 11:8) with which an event type's packet carries an address
/// (`address_lo` bits 31:3 and `address_hi`: ordinal3 and ordinal4, so 3 payload dwords), or None when the fetched sources define no
/// address for the type. One rule for every type:
///  - ZPASS_DONE (0x15, gfx10) and PIXEL_PIPE_STAT_DUMP (0x39): index 1. Mesa `radv_emit_event_write`: `PKT3(PKT3_EVENT_WRITE, 2, 0)`,
///    `EVENT_TYPE(V_028A90_PIXEL_PIPE_STAT_DUMP) | EVENT_INDEX(1)` or `EVENT_TYPE(V_028A90_ZPASS_DONE) | EVENT_INDEX(1)`, then `va`, `va >> 32`;
///  - SAMPLE_PIPELINESTAT (0x1e): index 2, the same function (`EVENT_INDEX(2)`);
///  - SAMPLE_STREAMOUTSTATS (0x20) and 1 to 3: index 3, the same function (`EVENT_INDEX(3)`); PAL
///    `event_index__me_event_write__sample_streamoutstats__GFX10` = 3.
/// PIXEL_PIPE_STAT_CONTROL (0x38) has no address: PAL `PM4_ME_EVENT_WRITE` `bitfieldsB` gives ordinal3 as `counter_id`, `stride` and
/// `instance_enable`, and Mesa `ac_cmdbuf.c` writes `PIXEL_PIPE_STATE_CNTL_COUNTER_ID | STRIDE | INSTANCE_EN_LO` and `INSTANCE_EN_HI` there.
/// PIXEL_PIPE_STAT_RESET (0x3a): the fetched sources define no payload for it (unconfirmed), so it has no rule here.
fn event_address_index(event_type: u32) -> Option<u32> {
    match event_type {
        0x15 | 0x39 => Some(1),
        EVENT_SAMPLE_PIPELINESTAT => Some(2),
        e if streamout_stat_event::<SealOff>(&mut Evaluation::off(), e) => Some(3),
        _ => None,
    }
}

/// A packet's address high dword with a bit above 47 set. PAL defines `address_hi` and `start_addr_hi` as the whole dword (no width), and
/// the fetched PM4 sources give no width of the address space a packet's address may name; the RDNA 2 ISA's 48-bit pointers (the V# base
/// bits 47:0, the 48-bit PC) are the width the engine already holds every guest pointer to (`guest::pointer_address`), so a wider value
/// is named and never read as an address or masked. Cost: one shift and compare per SET_PREDICATION or address-carrying event packet.
fn address_beyond_48_bits(hi: u32) -> bool {
    !event_address_high_fits::<SealOff>(&mut Evaluation::off(), hi)
}

#[inline(always)]
fn event_address_high_fits<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, hi: u32) -> bool {
    if hi >> 16 == 0 {
        rdna::decide!(P, evaluation, "translation.reader.packet.event_address_high.yes", true)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.event_address_high.no", false)
    }
}

/// The details of `predication_field_unmodelled`: the SET_PREDICATION field whose value has no rule.
const PRED_FIELD_CONTROL_BITS: u32 = 1;
const PRED_FIELD_OPERATION: u32 = 2;
const PRED_FIELD_NO_ADDRESS: u32 = 3;
const PRED_FIELD_ADDRESS_ALIGNMENT: u32 = 4;
const PRED_FIELD_ADDRESS_HIGH_BITS: u32 = 5;

/// The packets whose predicate bit the reader tests (`draw`, `dispatch`).
pub(super) fn draw_or_dispatch(opcode: u32) -> bool {
    draw_or_dispatch_with::<SealOff>(&mut Evaluation::off(), opcode)
}

#[inline(always)]
fn draw_or_dispatch_with<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, opcode: u32) -> bool {
    match opcode {
        op::DRAW_INDEX_2
            | op::DRAW_INDEX_AUTO
            | op::DRAW_INDEX_OFFSET_2
            | op::DRAW_INDIRECT
            | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI
            | op::DRAW_INDEX_INDIRECT_MULTI
            | op::DRAW_INDEX_MULTI_AUTO
            | op::DISPATCH_DIRECT
            | op::DISPATCH_INDIRECT => true,
        // The only registered caller has already failed PAYLOAD_MIN, which
        // is zero for all the draw and dispatch opcodes above.
        _ => rdna::decide!(P, evaluation, "translation.reader.packet.short_draw.non_draw", false),
    }
}

/// The private multi-instanced draw (`[NOP, DS_MAGIC, DRAW_INDEX_MULTI_INSTANCED, ...]`): a draw, so its predicate bit is the draw's
/// (`draw_multi_instanced`), not a packet the walk applies as if it had none.
fn private_draw(opcode: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
    opcode == op::NOP && n >= 2 && p(0) == DS_MAGIC && p(1) == pop::DRAW_INDEX_MULTI_INSTANCED
}

#[inline(always)]
fn private_marker<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
    if n >= 2 && p(0) == DS_MAGIC {
        rdna::decide!(P, evaluation, "translation.reader.packet.private_marker.yes", true)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.private_marker.no", false)
    }
}

#[inline(always)]
fn context_shadow_supported<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, selected: u32, n: u64, p: &dyn Fn(u64) -> u32,
) -> bool {
    if selected != 0 || (n > 1 && p(1) != 0) {
        rdna::decide!(P, evaluation, "translation.reader.packet.context_shadow.no", false)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.context_shadow.yes", true)
    }
}

#[inline(always)]
fn data_base<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, p: &dyn Fn(u64) -> u32) -> bool {
    if p(1) & 7 == 0 && p(0) == 5 {
        rdna::decide!(P, evaluation, "translation.reader.packet.base_data.yes", true)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.base_data.no", false)
    }
}

#[inline(always)]
fn argument_base<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, p: &dyn Fn(u64) -> u32, compute: bool,
) -> bool {
    if p(1) & 7 == 0 && (p(0) == 1 || (p(0) == 2 && compute)) {
        rdna::decide!(P, evaluation, "translation.reader.packet.base_args.yes", true)
    } else {
        rdna::decide!(P, evaluation, "translation.reader.packet.base_args.no", false)
    }
}

impl CpuPages {
    /// The pages of `vers` the gate lets through, with the submission numbering of the frame's trace. None when no page does.
    pub fn new(vers: Arc<Vec<CpuVer>>, holes: &[(String, u64)], subs: HashMap<(u32, u64), u32>) -> Option<CpuPages> {
        use super::issue::arena::{save_hole_besides_of, save_hole_of};
        let pages: HashSet<u64> = vers
            .iter()
            .map(|v| v.page)
            .filter(|&page| {
                let r = GuestRange { base: page, len: CPU_PAGE };
                save_hole_of(holes, r).is_some() && save_hole_besides_of(holes, r, REWROTE_KIND).is_none()
            })
            .collect();
        (!pages.is_empty()).then_some(CpuPages { vers, pages, subs })
    }

    /// Whether a page of `[a, a + len)` is one a submission sees in versions.
    fn touches(&self, a: u64, len: u64) -> bool {
        let (first, last) = (a & !(CPU_PAGE - 1), (a + len.max(1) - 1) & !(CPU_PAGE - 1));
        (first..=last).step_by(CPU_PAGE as usize).any(|p| self.pages.contains(&p))
    }

    /// The dword at `addr` in the version the submission `submit` of `queue` sees; None: the frame-start bytes are what it reads.
    fn word(&self, queue: u32, submit: u64, addr: u64) -> Option<u32> {
        if addr % 4 != 0 || !self.pages.contains(&(addr & !(CPU_PAGE - 1))) {
            return None;
        }
        super::issue::arena::cpu_word_of(&self.vers, *self.subs.get(&(queue, submit))?, addr)
    }
}

/// What a packet leaves the walk to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    Next,
    /// Skip this many dwords after the packet (COND_EXEC).
    Skip(u32),
    /// Go on in this buffer (address, dwords): a chained indirect buffer.
    Chain(u64, u32),
    /// End this buffer's walk (shutdown, a wait ended by it).
    Stop,
}

/// SET_PREDICATION state in force: every field of the packet (see `PredSeed`).
pub(super) type Pred = super::savefmt::PredSeed;

/// A packet as reached by one queue. The same guest address can be
/// reached more than once, including within a single submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PacketOccurrence {
    pub at: At,
    pub buffer: GuestRange,
    pub bytes: GuestRange,
}

/// The reaching SET_BASE. It supplies the address, while resource history
/// still has to prove who produced the contents at that address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawArgumentBase {
    pub source: PacketOccurrence,
    pub address: u64,
}

/// A graphics program register pair that the game can write independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphicsStage {
    Pixel,
    Vertex,
    Local,
    Geometry,
    Hull,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderRegistration {
    pub address: u64,
    pub number: u64,
}

/// The last reached write to either program word, with both words proven.
/// The registration identifies the object; it does not hold its guest bytes alive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphicsSelection {
    pub setter: PacketOccurrence,
    pub program: u64,
    pub registration: Option<ShaderRegistration>,
    words: [u32; 2],
}

impl GraphicsSelection {
    /// Check the identity attached to the immutable stage data the consumer will use.
    pub fn require_registration(self, decoded: ShaderRegistration) -> Result<(), &'static str> {
        let reached = self.registration.ok_or("shader_registration_unseen")?;
        if reached != decoded {
            return Err(super::draw::refusal::STAGE_CODE_CHANGED);
        }
        Ok(())
    }
}

/// A single draw occurrence and its register state, borrowed until issue returns.
/// A deferred consumer must retain the state and any stage data it will use.
pub(crate) type GraphicsSelections = [Option<GraphicsSelection>; regdisp::GRAPHICS_PROGRAM_LO.len()];

#[derive(Clone, Copy)]
pub struct DrawInput<'a> {
    pub context: &'a CommandCtx<'a>,
    pub occurrence: PacketOccurrence,
    graphics: Option<&'a GraphicsSelections>,
}

impl DrawInput<'_> {
    pub(crate) fn selections(self) -> Option<GraphicsSelections> {
        self.graphics.map(|_| std::array::from_fn(|index| {
            let selection = self.graphics?[index]?;
            (graphics_program_words(self.context.regs, index) == Some(selection.words)).then_some(selection)
        }))
    }

    pub fn stage(self, stage: GraphicsStage) -> Option<GraphicsSelection> {
        let index = stage as usize;
        let selection = self.graphics?[index]?;
        (graphics_program_words(self.context.regs, index) == Some(selection.words)).then_some(selection)
    }
}

fn graphics_program_words(regs: &Regs, index: usize) -> Option<[u32; 2]> {
    let lo = regdisp::GRAPHICS_PROGRAM_LO[index];
    (regs.proven(Space::Sh, lo) && regs.proven(Space::Sh, lo + 1))
        .then(|| [regs.get(Space::Sh, lo), regs.get(Space::Sh, lo + 1)])
}

/// What must be proved for the start-instance word of each selected argument record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndirectStartInstance {
    RequireZero { word_offset: u32 },
    UseRecord { slot: u8, word_offset: u32 },
}

/// An indirect draw request decoded from the reached packet. The recorder
/// must resolve the actual argument and index contents through resource history.
#[derive(Clone, Debug)]
pub struct IndirectDraw {
    pub occurrence: PacketOccurrence,
    pub base: DrawArgumentBase,
    pub offset: u32,
    /// The full span of all requested records. A zero draw count reads none.
    pub arguments: Option<GuestRange>,
    pub index: Option<IndexBinding>,
    pub draw_count: u32,
    pub stride: u32,
    pub count_word: Option<GuestRange>,
    /// Additional multi-draw controls for the recorder's interface checks.
    pub multi_control: Option<u32>,
    pub base_vertex_location: u32,
    pub start_instance_location: u32,
    pub initiator: u32,
    vertex: Option<GraphicsSelection>,
}

impl IndirectDraw {
    /// Match the packet destination to the declaration decoded from the selected
    /// registration. The caller still has to prove the record bytes at this issue.
    pub fn prove_start_instance(
        &self, decoded: ShaderRegistration, slot: Result<Option<u8>, &'static str>,
    ) -> Result<IndirectStartInstance, &'static str> {
        use crate::hle::libs::agc_cmd::{INDIRECT_GS_USER_DATA_0, INDIRECT_START_INSTANCE_NO_REGISTER};
        use super::draw::refusal;

        self.vertex.ok_or(refusal::INSTANCE_SLOT_UNREAD)?.require_registration(decoded)?;
        let slot = slot?;
        let location = self.start_instance_location;
        let user_registers = INDIRECT_GS_USER_DATA_0..INDIRECT_GS_USER_DATA_0 + 32;
        if location != INDIRECT_START_INSTANCE_NO_REGISTER && !user_registers.contains(&location) {
            return Err(refusal::INDIRECT_SGPR_LOCS);
        }
        if slot.is_some_and(|slot| slot >= 32) {
            return Err(refusal::INSTANCE_SLOT_UNREAD);
        }
        if location != INDIRECT_START_INSTANCE_NO_REGISTER
            && slot.map(|slot| INDIRECT_GS_USER_DATA_0 + u32::from(slot)) != Some(location)
        {
            return Err(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH);
        }
        let word_offset = if self.index.is_some() { 16 } else { 12 };
        Ok(match slot {
            Some(slot) => IndirectStartInstance::UseRecord { slot, word_offset },
            None => IndirectStartInstance::RequireZero { word_offset },
        })
    }
}

#[derive(Clone, Debug)]
pub struct IndexBinding {
    pub base: u64,
    /// Size of the bound index buffer in elements.
    pub count: u32,
    pub index_type_bits: Option<u32>,
}

/// A single offer to the queue's draw consumer. Decode only when that
/// consumer accepts typed input.
pub struct IndirectDrawInput<'a> {
    draw: DrawInput<'a>,
    base: Option<&'a DrawArgumentBase>,
}

impl<'a> IndirectDrawInput<'a> {
    pub fn draw(&self) -> DrawInput<'a> {
        self.draw
    }

    /// Decode the requested work without accessing the argument or index memory.
    pub fn decode(self) -> Result<IndirectDraw, &'static str> {
        use super::{draw::refusal, issue::seam::hole::ARENA_GAP, regs::regvalid::indexed_geometry};
        let c = self.draw.context;
        let &[offset, base_vertex_location, start_instance_location, fourth, ..] = c.payload else {
            return Err(name::PACKET_PAYLOAD_SHORT);
        };
        if c.predicated {
            return Err(refusal::DRAW_PREDICATED);
        }
        if c.bases_unknown & 1 != 0 {
            return Err(name::SET_BASE_UNKNOWN);
        }
        let base = *self.base.ok_or("argument_base_producer_unseen")?;
        let occurrence = self.draw.occurrence;
        let index = indexed_geometry(c.opcode).then(|| IndexBinding {
            base: c.index_base,
            count: c.index_count,
            index_type_bits: c.regs.proven(Space::Uc, REG_VGT_INDEX_TYPE)
                .then(|| c.regs.get(Space::Uc, REG_VGT_INDEX_TYPE) & 3),
        });
        let record_bytes = if index.is_some() { 20 } else { 16 };
        let (draw_count, stride, count_word, multi_control, initiator) =
            if matches!(c.opcode, op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
                let &[_, _, _, control, count, count_lo, count_hi, stride, initiator, ..] = c.payload else {
                    return Err(name::PACKET_PAYLOAD_SHORT);
                };
                let count_word = if control & (1 << 30) != 0 {
                    let address = addr64(count_lo, count_hi);
                    if address & 3 != 0 {
                        return Err(refusal::INDIRECT_ARGS_MISALIGNED);
                    }
                    address.checked_add(4).ok_or(ARENA_GAP)?;
                    (count != 0).then_some(GuestRange { base: address, len: 4 })
                } else {
                    None
                };
                (count, stride, count_word, Some(control), initiator)
            } else {
                (1, record_bytes, None, None, fourth)
            };
        let stride = if draw_count > 1 {
            if stride < record_bytes || stride & 3 != 0 {
                return Err(refusal::MULTI_STRIDE);
            }
            stride
        } else {
            record_bytes
        };
        let arguments = if draw_count == 0 {
            None
        } else {
            let address = base.address.checked_add(u64::from(offset)).ok_or(ARENA_GAP)?;
            if address & 3 != 0 {
                return Err(refusal::INDIRECT_ARGS_MISALIGNED);
            }
            let len = u64::from(draw_count - 1) * u64::from(stride) + u64::from(record_bytes);
            address.checked_add(len).ok_or(ARENA_GAP)?;
            Some(GuestRange { base: address, len })
        };
        Ok(IndirectDraw {
            occurrence,
            base,
            offset,
            arguments,
            index,
            draw_count,
            stride,
            count_word,
            multi_control,
            base_vertex_location,
            start_instance_location,
            initiator,
            vertex: self.draw.stage(GraphicsStage::Vertex),
        })
    }
}

/// A draw or dispatch the walk reached, with the state it runs under (the save tool's collector reads it).
pub struct CommandCtx<'a> {
    /// The queue, its title submission number and its packet number at this packet (the `At` of the command).
    pub queue: u32,
    pub submit: u64,
    pub seq: u64,
    pub opcode: u32,
    /// The packet's address.
    pub at: u64,
    /// The packet's payload dwords (at most 16).
    pub payload: &'a [u32],
    pub regs: &'a Regs,
    pub index_base: u64,
    pub index_count: u32,
    pub draw_indirect_base: u64,
    pub dispatch_indirect_base: u64,
    /// Which indirect bases a SET_BASE the reader does not decode may have changed since the last one it did (bit 0 the draw
    /// base, bit 1 the dispatch base): an indirect command that stands on one refuses (`set_base_unknown`).
    pub bases_unknown: u8,
    /// NUM_INSTANCES as the walk holds it (1 until a packet sets it): what a DRAW_INDEX_AUTO draws.
    pub num_instances: u32,
    /// NUM_INSTANCES was set on this queue (by its packet or SET_UCONFIG_REG_INDEX index 3) or a saved frame's seed carried it: a draw on a queue where it
    /// is not refuses `num_instances_unset` (no source gives the hardware's value before the first write; `num_instances` holds the old core's start value 1).
    pub num_instances_set: bool,
    /// The packet carries the predicate bit and a SET_PREDICATION is active.
    pub predicated: bool,
    /// The private DRAW_INDEX_MULTI_INSTANCED draw (handed over as a DRAW_INDEX_2 whose `num_instances` is the packet's own instance
    /// count): the address of its ids table (0: the packet names none). None for every other draw and dispatch.
    pub instance_ids: Option<u64>,
}

/// Called for every draw and dispatch packet, after it is counted.
pub trait CommandHook: Send {
    fn command(&mut self, c: &CommandCtx);
    /// Opt in before walking the setters that will be needed at draw issue.
    fn tracks_graphics_registrations(&self) -> bool { false }
    fn graphics_registration(&self, program: u64) -> Option<u64> {
        crate::hle::libs::agc::shader_registration(program)
    }
    fn draw_issue(&mut self, input: DrawInput<'_>) {
        self.command(input.context);
    }
    /// This is the single consumer call for an indirect draw packet.
    /// Legacy consumers use the packet view until they adopt typed input.
    fn indirect_draw(&mut self, input: IndirectDrawInput<'_>) {
        self.draw_issue(input.draw());
    }
    fn what_if_packet(&mut self, _at: At, _opcode: u32, _header: u32, _words: u64, _predicated: bool) {}
    fn what_if_dma_range(&mut self, _at: At, _base: u64, _len: u64, _state: super::effects::DmaInsert) {}
    fn what_if_dma_form(&mut self, _at: At, _control: u32, _command: u32) {}
    fn what_if_native_dma_check(
        &mut self, at: At, check: super::issue::allwhy::what_if::wifcomp::Check,
        part: u8, outcome: super::issue::allwhy::what_if::Outcome, value: Option<u64>,
        _predicate: super::issue::allwhy::what_if::wifcomp::NativePredicate,
    ) {
        self.what_if_dma_check(at, check, part, outcome, value);
    }

    fn what_if_dma_check(&mut self, _at: At, _check: super::issue::allwhy::what_if::wifcomp::Check,
        _part: u8, _outcome: super::issue::allwhy::what_if::Outcome, _value: Option<u64>) {}
    fn what_if_dma_timeout(&mut self, at: At, base: u64, len: u64, checks: super::effects::dma_ranges::TimeoutChecks) {
        checks.visits(base, len, |check, outcome, value| self.what_if_dma_check(at, check, 0, outcome, Some(value)));
    }
    fn what_if_packet_end(&mut self, _at: At, _flow: Flow, _private_opcode: Option<u32>) {}
    fn what_if_tail(&mut self, _at: At, _end: Option<u128>, _name: &'static str) {}
    fn what_if_reader(&mut self, _at: At, _check: TranslationCheck, _outcome: WhatIfOutcome, _operand: Option<u64>, _reason: &'static str) {}
    fn what_if_reader_predicate(&mut self, _at: At, _visit: ReaderPredicateVisit) {}
    fn with_what_if_reader_batch(&mut self, _evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {}
    fn with_what_if_reader_seal(&mut self, _evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {}
    fn flush_what_if_reader_seal(&mut self) {}
    fn with_what_if_packet_decisions(&mut self, _evaluate: &mut dyn FnMut(&mut rdna::seal::WitnessBatch, rdna::seal::Run)) {}
    fn supplies_short_packet_finding(&self) -> bool { false }
    fn replay_dispatch_packet(&mut self, _at: At, _opcode: u32, _regs: &Regs, _packet: &Result<DispatchPacket, &'static str>) {}
    fn replay_reader_finding(&mut self, _packet: Option<(At, u32, bool)>, _name: &'static str, _detail: u32) {}
    fn replay_reader_draw(&mut self, _at: At, _opcode: u32, _reason: Option<(&'static str, u32)>) {}
}

/// The outcome used by a real reader decision. The replay hook can carry
/// the visit into the report. It cannot construct one from a scripted row.
#[derive(Clone, Copy, Debug)]
pub struct ReaderPredicateVisit {
    check: TranslationCheck,
    outcome: WhatIfOutcome,
    operand: u64,
    reason: &'static str,
}

impl ReaderPredicateVisit {
    pub(crate) fn evidence(self) -> (TranslationCheck, WhatIfOutcome, u64, &'static str) {
        (self.check, self.outcome, self.operand, self.reason)
    }

    pub(crate) fn decisive_branch(self) -> Option<(&'static str, &'static str, bool)> {
        match (self.check, self.outcome) {
            (TranslationCheck::Site(site), WhatIfOutcome::Exact(pass)) if site == sites::WALK_IN_RANGE => {
                Some(("packet_extent", if pass { "extent_fits" } else { "extent_truncated" }, pass))
            }
            _ => None,
        }
    }
}

/// A command buffer as the walk reads it: small buffers copied, larger ones read from memory.
#[derive(Clone)]
struct Fetched {
    base: u64,
    words: Vec<u32>,
}

impl Fetched {
    fn copies(host: &dyn Host, base: u64, size: u32, whole: bool) -> bool {
        size > 0 && (size <= FETCH_DWORDS || whole) && host.valid(base, 4 * size as u64)
    }

    /// `whole`: copy any size (a traced window).
    fn new(host: &dyn Host, base: u64, size: u32, whole: bool) -> Fetched {
        let n = size as usize;
        let copy = Self::copies(host, base, size, whole);
        // One view of the whole buffer when the host can give it (one copy); else dword by dword (a hole is named there).
        let words = match copy.then(|| host.view(base, n as u64)).flatten() {
            Some(v) => v.to_vec(),
            None if copy => (0..n as u64).map(|i| host.rd32(base + 4 * i)).collect(),
            None => Vec::new(),
        };
        Fetched { base, words }
    }

    /// The packets the CPU streams behind a REWIND: read live.
    fn live(base: u64) -> Fetched {
        Fetched { base, words: Vec::new() }
    }

    /// The dword at `a`: fetched, or live memory past the fetched range.
    #[inline]
    fn rd(&self, host: &dyn Host, a: u64) -> u32 {
        if a >= self.base {
            if let Some(&w) = self.words.get(((a - self.base) / 4) as usize) {
                return w;
            }
        }
        host.rd32(a)
    }
}

pub struct Reader<D: ReplayDiagnostics = NoDiag> {
    diagnostic_packet: D::ReaderPacket,
    cp_seal: <D::WhatIf as super::issue::allwhy::what_if::Policy>::CpSealQueue,
    pub name: String,
    pub queue: u32,
    pub compute: bool,
    pub(super) host: Arc<dyn Host>,
    pub(super) book: Arc<LabelBook>,
    pub regs: Regs,
    pub counts: Counts,
    pub skips: Skips,
    /// Stops met and not yet published (the stream could not be read).
    pub stops: Vec<&'static str>,
    /// RELEASE_MEM packets by DATA_SEL and INT_SEL (8 x 8).
    pub release_kinds: [u64; 64],
    /// Set while a wait polls (submitters must not wait for this queue then).
    pub wait_flag: Option<&'static AtomicBool>,
    pub trace: Option<Arc<TraceWriter>>,
    /// Overrides the process's flip consumer (tests).
    pub sink: Option<Arc<dyn FlipSink>>,
    /// Sees every draw and dispatch (the save tool); None in the live native reader.
    pub hook: Option<Box<dyn CommandHook>>,
    /// Lane S: the native submit and completion state and this queue's slot in it. None: the step 1 label path
    /// (labels written the moment their packet is reached), unchanged.
    pub spine: Option<(Arc<Spine>, usize)>,
    /// Lane S: why this reader could not attach to the spine (it stops by this name at its first submission).
    pub spine_error: Option<&'static str>,
    /// A stop happened inside the current game submission.
    sub_stopped: bool,
    /// Compute dispatch accounting and the dispatch consumer (`compute.rs`); None: dispatches are only counted by form.
    pub cs: Option<ComputeBook>,
    /// M3 (live consumers, `live.rs`): the queue's CP operations that go in its command stream, and the guard of what the
    /// consumers read. None (the default, and every replay): the reader runs its CP operations on the CPU as before.
    pub live: Option<Arc<dyn super::effects::LiveCp>>,
    /// The live engine's LOD feedback for this queue (`lodfeed`): where the LOD_STATS packet goes. None: the packet writes nothing and is
    /// skipped by name (`lod_stats_not_written`: a replay has no feedback buffer).
    pub lod: Option<Arc<dyn super::lodfeed::LodSink>>,
    pub(super) index_base: u64,
    pub(super) index_count: u32,
    pub(super) num_instances: u32,
    /// NUM_INSTANCES was set by a packet or a seed (see `CommandCtx::num_instances_set`).
    pub(super) num_instances_set: bool,
    pub(super) draw_indirect_base: u64,
    draw_argument_base: Option<DrawArgumentBase>,
    command_buffer: GuestRange,
    graphics: Option<[Option<GraphicsSelection>; regdisp::GRAPHICS_PROGRAM_LO.len()]>,
    pub(super) dispatch_indirect_base: u64,
    /// See `CommandCtx::bases_unknown`.
    pub(super) bases_unknown: u8,
    /// SET_BASE base_index 5 (PAL `indirect_data_base`), per shader type (graphics, compute): the base a DMA_DATA's indirect address is added to. Like the
    /// other persistent CP state it stays across submissions of the queue (this reader lives as long as the queue), and a saved frame's walk starts with the
    /// one its `RegSeed` holds (`IndirectSeed`): `Absent` until a SET_BASE sets it, `Unrecorded` when the seed's source did not record it.
    pub(super) indirect_data_base: [DataBase; 2],
    /// The two shader types' independent SET_BASE index 4 addresses for indexed register loads.
    register_load_base: [Option<(u64, bool)>; 2],
    pub(super) pred: Option<Pred>,
    ctx_stack: Vec<super::regs::ContextState>,
    /// The validated LOAD_*_REG input, reused by the next packet on this queue.
    load_pairs_scratch: Vec<(u32, u32)>,
    pub(super) markers: u32,
    depth: u32,
    /// The packet being executed.
    pub(super) cur_packet: u64,
    /// Waiting time inside the current top-level walk (ns): taken out of the reader's CPU time.
    pub(super) in_wait_ns: u64,
    /// A stop ended this walk: every enclosing buffer ends too.
    abandon: bool,
    /// The pages the CPU rewrote in a saved frame, as the submission of this reader sees them (`CpuPages`); None: the host's
    /// memory is read as it is (the live reader, a trace replay).
    pub cpu_pages: Option<Arc<CpuPages>>,
    /// The direct walks' ownership claims this reader judges (`ownership`): the process's ledger for a live graphics reader
    /// once a walk has claimed, else None (nothing judged). Evidence only: the reader records every draw itself.
    pub(in crate::gpu::native_frame) owned: Option<&'static ownership::Ledger>,
    owned_tracker: ownership::Tracker,
    /// The live engine's arena this reader's consumers record through (`attach_order`). With the spine slot it is the native
    /// ordering a claim this reader judges is kept with (`ownership::OrderAt`). None: no ordering is given (nothing assumed).
    order_arena: Option<Arc<super::live::LiveArena>>,
}

impl Reader {
    pub fn new(name: &str, queue: u32, compute: bool, host: Arc<dyn Host>, book: Arc<LabelBook>) -> Self {
        Self::with_diagnostics(name, queue, compute, host, book)
    }
}

impl<D: ReplayDiagnostics> Reader<D> {
    pub(super) fn with_diagnostics(name: &str, queue: u32, compute: bool, host: Arc<dyn Host>, book: Arc<LabelBook>) -> Self {
        Self {
            diagnostic_packet: D::ReaderPacket::default(),
            cp_seal: <D::WhatIf as super::issue::allwhy::what_if::Policy>::cp_seal_queue(&book),
            name: name.to_string(),
            queue,
            compute,
            host,
            book,
            regs: Regs::new(),
            counts: Counts::default(),
            skips: Skips::default(),
            stops: Vec::new(),
            release_kinds: [0; 64],
            wait_flag: None,
            trace: None,
            sink: None,
            hook: None,
            spine: None,
            spine_error: None,
            sub_stopped: false,
            cs: None,
            live: None,
            lod: None,
            index_base: 0,
            index_count: 0,
            num_instances: 1,
            num_instances_set: false,
            draw_indirect_base: 0,
            draw_argument_base: None,
            command_buffer: GuestRange { base: 0, len: 0 },
            graphics: None,
            dispatch_indirect_base: 0,
            bases_unknown: 0,
            indirect_data_base: [DataBase::Absent; 2],
            register_load_base: [None; 2],
            pred: None,
            ctx_stack: Vec::new(),
            load_pairs_scratch: Vec::new(),
            markers: 0,
            depth: 0,
            cur_packet: 0,
            in_wait_ns: 0,
            abandon: false,
            cpu_pages: None,
            owned: None,
            owned_tracker: ownership::Tracker::default(),
            order_arena: None,
        }
    }

    /// The live engine's arena this reader's consumers record through (`live::install`, the same engine whose spine slot the
    /// reader holds): a direct walk's claim this reader judges keeps this queue's ordering (`ownership::OrderAt`), so the walk
    /// can be ordered on exactly the queue that owns its packets. Evidence only: nothing is withheld or recorded elsewhere.
    pub(in crate::gpu::native_frame) fn attach_order(&mut self, arena: Arc<super::live::LiveArena>) {
        self.order_arena = Some(arena);
    }

    /// The dword at `a` the command processor reads now: a page the CPU rewrote in this frame is read as this submission saw it.
    pub(super) fn cpu_rd32(&self, a: u64) -> u32 {
        if let Some(w) = self.cpu_pages.as_ref().and_then(|c| c.word(self.queue, self.counts.submits, a)) {
            return w;
        }
        self.host.rd32(a)
    }

    /// The qword at `a` the command processor reads now (`cpu_rd32`).
    pub(super) fn cpu_rd64(&self, a: u64) -> u64 {
        match &self.cpu_pages {
            Some(c) if c.touches(a, 8) => u64::from(self.cpu_rd32(a)) | u64::from(self.cpu_rd32(a + 4)) << 32,
            _ => self.host.rd64(a),
        }
    }

    /// Counts each dispatch under its program's registered content hash (`NFRAME CS` rows).
    pub fn enable_compute(&mut self, registry: Arc<dyn ProgramRegistry>) {
        self.cs = Some(ComputeBook::new(registry));
    }

    pub fn reg(&self, space: Space, index: u32) -> u32 {
        self.regs.get(space, index)
    }

    /// Starts this queue from the state the old core had at a frame's start (a saved frame): the register
    /// arrays, the fields earlier frames set, the context stack and the predicate. Call before the first
    /// submission. (The predicate is kept but not applied, as everywhere here; the save names it open.)
    pub fn seed(&mut self, s: &RegSeed) {
        self.regs.seed_words(&s.ctx, &s.sh, &s.uc);
        self.ctx_stack = s.stack.iter().map(|w| super::regs::ContextState::from_words(w.clone())).collect();
        self.index_base = s.index_base;
        self.index_count = s.index_count;
        self.num_instances = s.num_instances;
        self.num_instances_set = true;
        self.draw_indirect_base = s.draw_indirect_base;
        // The seed holds the address but has no reaching packet occurrence.
        self.draw_argument_base = None;
        self.graphics = None;
        self.dispatch_indirect_base = s.dispatch_indirect_base;
        self.pred = s.pred;
        // The SET_BASE state: a seed that records it gives the queue's own; one that does not (a version 1 file, the old core's snapshot) leaves the
        // base_index 5 bases unrecorded, which a DMA_DATA that needs one names (`dma_data_indirect_base_not_in_seed`) and no undecoded SET_BASE is assumed.
        match s.indirect {
            Some(i) => {
                self.indirect_data_base = i.data_base;
                self.bases_unknown = i.unknown;
            }
            None => {
                self.indirect_data_base = [DataBase::Unrecorded; 2];
                self.bases_unknown = 0;
            }
        }
        regdisp::seed_pass(&mut self.regs);
    }

    /// The queue's state as `seed` takes it.
    pub fn state(&self) -> RegSeed {
        RegSeed {
            ctx: self.regs.ctx.clone(),
            sh: self.regs.sh.clone(),
            uc: self.regs.uc.clone(),
            stack: self.ctx_stack.iter().map(|c| c.words().to_vec()).collect(),
            index_base: self.index_base,
            index_count: self.index_count,
            num_instances: self.num_instances,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: self.dispatch_indirect_base,
            pred: self.pred,
            // Nothing recorded (every base unrecorded, none undecoded) is what a seed without the field means: it round-trips as the same.
            indirect: (self.indirect_data_base != [DataBase::Unrecorded; 2] || self.bases_unknown != 0)
                .then_some(IndirectSeed { data_base: self.indirect_data_base, unknown: self.bases_unknown }),
        }
    }

    /// Attaches the reader to the native submit and completion state (lane S): its labels, interrupts and waits go through
    /// the queue's timeline from now on. A queue the table cannot hold is a stop by name at the first submission.
    pub fn attach_spine(&mut self, spine: Arc<Spine>) {
        let short = self.name.strip_prefix("gpu-").unwrap_or(&self.name).to_string();
        match spine.attach(self.queue, &short) {
            Ok(slot) => self.spine = Some((spine, slot)),
            Err(Stop(n)) => self.spine_error = Some(n),
        }
    }

    /// One title submission: its command buffers, in order.
    pub fn run_submission(&mut self, bufs: &[(u64, u32)]) {
        if let Some(n) = self.spine_error {
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                for &(start, size) in bufs {
                    self.what_if_suffix(start, 4 * u64::from(size), n);
                }
            }
            self.stop(n, 0);
            return;
        }
        self.counts.submits += 1;
        self.sub_stopped = false;
        if let Some(l) = &self.live {
            l.before_submission();
            if cfg!(any(test, debug_assertions)) && self.owned.is_none() && !self.compute {
                self.owned = ownership::installed();
            }
        }
        if let Some(t) = self.trace.as_ref().filter(|t| t.active()) {
            t.record(self.queue, super::trace::KIND_SUBMISSION_START, self.counts.submits, &[]);
        }
        for &(addr, size) in bufs {
            self.walk_buffer(addr, size);
        }
        if let Some(ledger) = self.owned {
            self.owned_tracker.end(ledger);
        }
        // The register census of the whole submission, once (R13 `reg_*`): the writes of every buffer above were only counted.
        regdisp::fold(&mut self.regs.pending, &mut self.skips);
        if let Some((s, slot)) = self.spine.clone() {
            // The submission's batch closes, everything the queue holds is submitted, and complete_through can follow.
            if let Err(Stop(n)) = s.end_submission(slot, self.counts.submits, !self.sub_stopped) {
                self.stop(n, 0);
            }
        }
    }

    /// Walks one command buffer (`size` dwords at `addr`); the reader's CPU time (without the
    /// time it waited) is added to `counts.busy_ns`.
    pub fn run(&mut self, addr: u64, size: u32) {
        self.walk_buffer(addr, size);
        regdisp::fold(&mut self.regs.pending, &mut self.skips);
    }

    fn walk_buffer(&mut self, addr: u64, size: u32) {
        let t = Instant::now();
        self.in_wait_ns = 0;
        self.abandon = false;
        self.walk(addr, size, 0);
        let wall = t.elapsed().as_nanos() as u64;
        self.counts.busy_ns += wall.saturating_sub(self.in_wait_ns);
    }

    #[inline(always)]
    pub(super) fn cp_evaluation(
        &mut self, row: rdna::seal::RowKey<'static>, specialization: &'static str,
    ) -> Option<rdna::seal::Evaluation<'_, rdna::seal::On>> {
        use super::issue::allwhy::what_if::Policy as _;
        use rdna::seal::{Input, Occurrence, Provenance, Run};
        if !D::WhatIf::ENABLED {
            return None;
        }
        let (at, _, _) = (*D::packet(&mut self.diagnostic_packet))?;
        D::WhatIf::cp_evaluation(&mut self.cp_seal, |capture| Input {
            row,
            scenario: "cp-replay",
            class: "command_operands",
            occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: 0 },
            run: Run::Replay { capture },
            provenance: Provenance::Exact { facts: row.prerequisite },
            device_offer: 0,
            specialization,
        })
    }

    #[inline(always)]
    pub(super) fn observe_dma_check(
        &mut self, check: super::issue::allwhy::what_if::wifcomp::Check, part: u8,
        outcome: super::issue::allwhy::what_if::Outcome, value: Option<u64>,
    ) {
        if <D::WhatIf as super::issue::allwhy::what_if::Policy>::ENABLED
            && let Some((at, _, _)) = *D::packet(&mut self.diagnostic_packet)
            && let Some(hook) = &mut self.hook
        {
            hook.what_if_dma_check(at, check, part, outcome, value);
        }
    }

    #[inline(always)]
    pub(super) fn observe_native_dma_check(
        &mut self, check: super::issue::allwhy::what_if::wifcomp::Check, part: u8,
        outcome: super::issue::allwhy::what_if::Outcome, value: Option<u64>,
        predicate: super::issue::allwhy::what_if::wifcomp::NativePredicate,
    ) {
        if <D::WhatIf as super::issue::allwhy::what_if::Policy>::ENABLED
            && let Some((at, _, _)) = *D::packet(&mut self.diagnostic_packet)
            && let Some(hook) = &mut self.hook
        {
            hook.what_if_native_dma_check(at, check, part, outcome, value, predicate);
        }
    }

    #[inline(always)]
    pub(super) fn observe_dma_timeout(&mut self, base: u64, len: u64, checks: super::effects::dma_ranges::TimeoutChecks) {
        if <D::WhatIf as super::issue::allwhy::what_if::Policy>::ENABLED
            && let Some((at, _, _)) = *D::packet(&mut self.diagnostic_packet)
            && let Some(hook) = &mut self.hook
        {
            hook.what_if_dma_timeout(at, base, len, checks);
        }
    }

    pub(super) fn note_dma_range(&mut self, base: u64, len: u64) {
        use super::issue::allwhy::what_if::Policy as _;
        let state = if D::WhatIf::ENABLED {
            let book = self.book.clone();
            match self.cp_evaluation(super::effects::dma_ranges::INSERT, "DMA range booking") {
                Some(mut evaluation) => book.note_block_write_with(base, len, &mut evaluation),
                None => book.note_block_write(base, len),
            }
        } else {
            self.book.note_block_write(base, len)
        };
        if <D::WhatIf as super::issue::allwhy::what_if::Policy>::ENABLED
            && let Some((at, _, _)) = *D::packet(&mut self.diagnostic_packet)
            && let Some(hook) = &mut self.hook
        {
            hook.what_if_dma_range(at, base, len, state);
        }
    }

    #[inline(always)]
    pub(super) fn note_skip(&mut self, name: &'static str) {
        self.note_skip_detail(name, NO_DETAIL);
    }

    #[inline(always)]
    pub(super) fn note_skip_detail(&mut self, name: &'static str, detail: u32) {
        self.skips.note_detail(name, detail);
        if D::ENABLED {
            let packet = *D::packet(&mut self.diagnostic_packet);
            if let Some(hook) = &mut self.hook {
                hook.replay_reader_finding(packet, name, detail);
            }
        }
    }

    fn replay_unindexed_finding(&mut self, name: &'static str, detail: u32) {
        if let Some(hook) = &mut self.hook {
            hook.replay_reader_finding(None, name, detail);
        }
    }

    pub(super) fn stop(&mut self, why: &'static str, at: u64) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.what_if_tail(at, None, why);
        }
        self.note_stop(why, at);
    }

    fn stop_range(&mut self, why: &'static str, log_at: u64, start: u64, len: u64) {
        self.what_if_suffix(start, len, why);
        self.note_stop(why, log_at);
    }

    fn note_stop(&mut self, why: &'static str, at: u64) {
        #[cfg(test)]
        super::resource::fixtures::joined::commands::note_stop(why, at);
        if !self.stops.contains(&why) {
            self.stops.push(why);
        }
        crate::error!("native_frame[{}]: stream not readable at {at:#x}: {why}", self.name);
        self.abandon = true;
        self.sub_stopped = true;
    }

    fn what_if_suffix(&mut self, start: u64, len: u64, cause: &'static str) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED && len != 0 {
            self.what_if_tail(start, Some(u128::from(start) + u128::from(len)), cause);
            if len >= 4 {
                let versions = self.cpu_pages.as_ref();
                let held = match versions.and_then(|pages| pages.word(self.queue, self.counts.submits, start)) {
                    Some(word) => Ok((word, false)),
                    None => self.host.what_if_command_word(start).map(|(word, tainted)| {
                        (word, tainted || versions.is_some_and(|pages| pages.touches(start, 4)))
                    }),
                };
                match held {
                    Ok((word, tainted)) => {
                        let pass = packet_extent(header_extent(word), len) == PacketExtent::Fits;
                        let outcome = if tainted { WhatIfOutcome::Tainted { pass, source: "shadow_held_suffix_header" } } else { WhatIfOutcome::Exact(pass) };
                        self.what_if_reader(start, TranslationCheck::StreamTail, outcome,
                            Some(u64::from(word)), "shadow_held_suffix_header");
                    }
                    Err(reason) => self.what_if_reader(start, TranslationCheck::StreamTail,
                        missing_header_extent_domain(len), Some(len), reason),
                }
            }
        }
    }

    fn what_if_tail(&mut self, packet: u64, end: Option<u128>, cause: &'static str) {
        if let Some(hook) = &mut self.hook {
            hook.what_if_tail(At { queue: self.queue, submit: self.counts.submits, packet, seq: self.counts.packets }, end, cause);
        }
    }

    #[inline(always)]
    fn what_if_reader(&mut self, packet: u64, check: TranslationCheck, outcome: WhatIfOutcome, operand: Option<u64>, reason: &'static str) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(hook) = &mut self.hook {
            hook.what_if_reader(At { queue: self.queue, submit: self.counts.submits, packet, seq: self.counts.packets }, check, outcome, operand, reason);
        }
    }

    #[inline(always)]
    fn reader_source(&mut self, at: At, site: sites::Site, outcome: WhatIfOutcome, operand: Option<u64>, reason: &'static str) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(hook) = &mut self.hook {
            hook.what_if_reader(at, TranslationCheck::Site(site), outcome, operand, reason);
            let decision = match outcome {
                WhatIfOutcome::Exact(pass) | WhatIfOutcome::Selector { taken: pass, .. } => Some(pass),
                _ => None,
            };
            if let Some((exit, taken, route)) = decision.and_then(|pass| sites::exit_for(site, pass)) {
                hook.what_if_reader(at, TranslationCheck::Site(exit), WhatIfOutcome::Selector { taken, route }, operand, "-");
            }
        }
    }

    #[inline(always)]
    pub(super) fn reader_at(&self, packet: u64) -> At {
        At { queue: self.queue, submit: self.counts.submits, packet, seq: self.counts.packets }
    }

    #[inline(always)]
    fn reader_check(&mut self, at: u64, site: sites::Site, pass: bool, value: u64, reason: &'static str) -> bool {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.reader_predicate(at, site, WhatIfOutcome::Exact(pass), pass, value, reason);
        }
        pass
    }

    #[inline(always)]
    fn reader_selector(&mut self, at: u64, site: sites::Site, taken: bool, value: u64, route: &'static str) -> bool {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.reader_predicate(at, site, WhatIfOutcome::Selector { taken, route }, taken, value, "-");
        }
        taken
    }

    // The callers eliminate this branch for the disabled policy. Leave
    // visit construction out of the recursive command walk, so nested IBs
    // do not retain all of its temporary records at every level in debug.
    #[inline(never)]
    fn reader_predicate(&mut self, at: u64, site: sites::Site, outcome: WhatIfOutcome, decision: bool, operand: u64, reason: &'static str) {
        let mut visit = ReaderPredicateVisit { check: TranslationCheck::Site(site), outcome, operand, reason };
        self.emit_reader_visit(at, visit);
        if let Some((exit, taken, route)) = sites::exit_for(site, decision) {
            visit.check = TranslationCheck::Site(exit);
            visit.outcome = WhatIfOutcome::Selector { taken, route };
            visit.reason = "-";
            self.emit_reader_visit(at, visit);
        }
        if let Some(check) = sites::reader_rule(site) {
            visit.check = check;
            visit.outcome = outcome;
            visit.reason = reason;
            self.emit_reader_visit(at, visit);
        }
    }

    #[inline(always)]
    fn emit_reader_visit(&mut self, at: u64, visit: ReaderPredicateVisit) {
        self.emit_reader_visit_at(self.reader_at(at), visit);
    }

    #[inline(never)]
    fn emit_reader_visit_at(&mut self, at: At, visit: ReaderPredicateVisit) {
        if let Some(hook) = &mut self.hook {
            hook.what_if_reader_predicate(at, visit);
        } else {
            #[cfg(test)]
            super::issue::allwhy::what_if::witness_audit::collect_reader_without_hook(at, visit);
        }
    }

    #[inline(always)]
    fn reader_disposition(&mut self, at: At, site: sites::Site, route: &'static str, operand: u64) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.emit_reader_disposition(at, site, route, operand);
        }
    }

    #[inline(never)]
    fn emit_reader_disposition(&mut self, at: At, site: sites::Site, route: &'static str, operand: u64) {
        self.emit_reader_visit_at(at, ReaderPredicateVisit {
            check: TranslationCheck::Site(site),
            outcome: WhatIfOutcome::Disposition { route, encodings: None },
            operand,
            reason: "-",
        });
    }

    #[inline(always)]
    fn reader_static(&mut self, at: u64, site: sites::Site, pass: bool, value: u64, domain: &'static str) -> bool {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.emit_reader_visit(at, ReaderPredicateVisit {
                check: TranslationCheck::Site(site),
                outcome: WhatIfOutcome::Policy { pass },
                operand: value,
                reason: domain,
            });
        }
        pass
    }

    #[inline(always)]
    fn reader_rule_predicate(&mut self, at: u64, check: TranslationCheck, pass: bool, operand: u64, reason: &'static str) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.emit_reader_visit(at, ReaderPredicateVisit { check, outcome: WhatIfOutcome::Exact(pass), operand, reason });
        }
    }

    #[inline(always)]
    fn check_packet_extent(&mut self, at: u64, dwords: Option<u64>, bytes: u64) -> PacketExtent {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            return self.observe_packet_extent(at, dwords, bytes);
        }
        packet_extent(dwords, bytes)
    }

    #[inline(never)]
    fn observe_packet_extent(&mut self, at: u64, dwords: Option<u64>, bytes: u64) -> PacketExtent {
        let command = self.reader_at(at);
        let mut observed = None;
        if let Some(hook) = self.hook.as_mut() {
            hook.with_what_if_reader_seal(&mut |batch, run| {
                observed = Some(extent::observe(batch, run, command, dwords, bytes, true));
            });
            if observed.is_none() {
                hook.with_what_if_reader_batch(&mut |batch, run| {
                    observed = Some(extent::observe(batch, run, command, dwords, bytes, false));
                });
            }
        }
        let result = observed.unwrap_or_else(|| packet_extent(dwords, bytes));
        self.record_packet_extent(at, dwords, bytes, result);
        result
    }

    #[inline(never)]
    fn record_packet_extent(&mut self, at: u64, dwords: Option<u64>, bytes: u64, extent: PacketExtent) {
        let (taken, route, reason) = match extent {
            PacketExtent::Fits => (true, "extent_fits", "-"),
            PacketExtent::Truncated => (false, "extent_truncated", name::PACKET_PAST_RANGE_END),
            PacketExtent::Unknown => (false, "extent_undefined", name::STOP_BAD_HEADER),
        };
        if let Some(dwords) = dwords {
            self.reader_check(at, sites::WALK_IN_RANGE, taken, 4 * dwords, reason);
        }
        self.what_if_reader(at, TranslationCheck::StreamTail, WhatIfOutcome::Selector { taken, route }, Some(bytes), reason);
    }

    #[inline(always)]
    fn payload_contains(index: u64, limit: usize, site: sites::Site, seal: Option<&fixtrreadb::PayloadSeals>) -> (bool, Option<ReaderPredicateVisit>) {
        let view = site == sites::WALK_VIEW_INDEX;
        let inside = if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(seal) = seal {
            seal.contains(index, limit, view)
        } else {
            fixtrreadb::payload_index_off(index, limit, view)
        };
        let visit = if <D::WhatIf as WhatIfPolicy>::ENABLED {
            Some(ReaderPredicateVisit {
                check: TranslationCheck::Site(site),
                outcome: WhatIfOutcome::Selector { taken: inside, route: "argument_from_local_payload" },
                operand: index,
                reason: "-",
            })
        } else {
            None
        };
        (inside, visit)
    }

    #[inline(always)]
    fn view_word(index: u64, view: &super::effects::Words, fallback: impl FnOnce() -> u32, remember: impl FnOnce(Option<ReaderPredicateVisit>)) -> u32 {
        Self::sealed_view_word(index, view, fallback, remember, None)
    }

    #[inline(always)]
    fn sealed_view_word(index: u64, view: &super::effects::Words, fallback: impl FnOnce() -> u32, remember: impl FnOnce(Option<ReaderPredicateVisit>), seal: Option<&fixtrreadb::PayloadSeals>) -> u32 {
        let (inside, visit) = Self::payload_contains(index, view.len(), sites::WALK_VIEW_INDEX, seal);
        remember(visit);
        if inside { view.get(index as usize) } else { fallback() }
    }

    fn shadow_branch(&mut self, at: u64, ctl: u32, mask: u64, reference: u64, args: &dyn Fn(u64) -> u32) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let condition = sites::branch_domain((ctl >> 8) & 7, mask, reference, compare);
            for site in [sites::BRANCH_COMPARE, sites::PRIVATE_BRANCH_TARGET_ROUTE] {
                self.what_if_reader(at, TranslationCheck::Site(site), condition, None, "-");
            }
            let valid = |base| branch_target_present(addr64(args(base), args(base + 1)), args(base + 2) & 0xF_FFFF);
            let (false_target, true_target) = (valid(10), valid(7));
            let targets = sites::branch_targets(condition, false_target, true_target);
            if ctl & 3 == 1 {
                for site in [sites::BRANCH_CHAIN_TARGET, sites::PRIVATE_BRANCH_CHAIN_RETURN] {
                    self.what_if_reader(at, TranslationCheck::Site(site), targets, None, name::BRANCH_CHAIN_NO_TARGET);
                }
                self.what_if_reader(at, TranslationCheck::Site(sites::PRIVATE_BRANCH_NO_TARGET),
                    sites::branch_targets(condition, !false_target, !true_target), None, name::BRANCH_CHAIN_NO_TARGET);
            } else {
                self.what_if_reader(at, TranslationCheck::Site(sites::BRANCH_CALL_TARGET), targets, None, "-");
            }
        }
    }

    fn shadow_short_payload(&mut self, at: u64, opcode: u32, count: u64, fetched: &Fetched) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            if matches!(opcode, op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG) {
                if count == 4 {
                    self.what_if_reader(at, TranslationCheck::ReaderLoadLayout,
                        WhatIfOutcome::Unresolved("load_register_run_operands_unavailable"),
                        Some(count), name::LOAD_PACKET_LAYOUT_UNMODELLED);
                    return;
                }
                // The header and its declared count are known. For missing
                // AGC pair-layout operands, use only the proved fetch prefix.
                // The low two address bits select the direct pair layout.
                self.what_if_reader(at, TranslationCheck::ReaderLoadLayout,
                    WhatIfOutcome::Exact(count == 3), Some(count), name::LOAD_PACKET_LAYOUT_UNMODELLED);
                if count != 3 { return; }
                let prefix = |index: u64| {
                    let offset = (at + 4 * (index + 1)).checked_sub(fetched.base)?;
                    fetched.words.get((offset / 4) as usize).copied()
                };
                let index = prefix(0).map(|word| word & 3);
                let direct = index.map_or(WhatIfOutcome::Finite { encodings: 4, pass_bits: 1 }, |index| WhatIfOutcome::Exact(index == 0));
                self.what_if_reader(at, TranslationCheck::ReaderLoadIndex, direct, index.map(u64::from), name::LOAD_PACKET_INDEX_UNMODELLED);
                if index.is_none_or(|index| index == 0) {
                    let pairs = prefix(2);
                    let empty = pairs.map_or(WhatIfOutcome::Interval { pass_through: 0 }, |pairs| WhatIfOutcome::Exact(pairs == 0));
                    self.what_if_reader(at, TranslationCheck::ReaderLoadCount, empty, pairs.map(u64::from), "register_pair_count_if_direct_layout");
                }
            } else if opcode == op::COND_EXEC {
                self.what_if_reader(at, TranslationCheck::ReaderControl,
                    WhatIfOutcome::Unresolved("cond_exec_packet_operands_unavailable"), None, name::COND_EXEC_UNREADABLE);
                self.what_if_reader(at, TranslationCheck::Site(sites::COND_WORD),
                    WhatIfOutcome::MaskEqual { mask: u32::MAX, expected: 0 }, None, "cond_exec_predicate_if_word_readable");
            }
        }
    }

    /// A buffer reached through an indirect-buffer packet or a branch.
    fn nested(&mut self, base: u64, size: u32, at: u64) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED
            && let Some((run, mut batch)) = self.begin_packet_witnesses()
        {
            let walk = self.nested_admission::<SealOn>(&mut batch, Some(run), base, size, at);
            self.finish_packet_witnesses(run, batch);
            if walk {
                self.walk(base, size, 1);
            }
            return;
        }
        if self.nested_admission::<SealOff>(&mut (), None, base, size, at) {
            self.walk(base, size, 1);
        }
    }

    #[inline(always)]
    fn nested_admission<P: PacketPolicy>(
        &mut self,
        batch: &mut P::Batch,
        run: Option<SealRun>,
        base: u64,
        size: u32,
        at: u64,
    ) -> bool {
        if {
            let (mut evaluation, taken) =
                evaluate::<P, packet_seal::NestedSize>(batch, run, || self.reader_at(at), size);
            let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.nested_size.consume", taken);
            self.reader_source(self.reader_at(at), sites::NESTED_SIZE,
                WhatIfOutcome::Selector { taken, route: "empty_indirect_call" }, Some(u64::from(size)), "-");
            taken
        } {
            return {
                let mut evaluation = packet_seal::begin::<P>(
                    batch, run, || self.reader_at(at), packet_seal::NestedEmptyReturn::ROW, packet_seal::NestedEmptyReturn::FACTS,
                );
                let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.nested_empty_return.taken", false);
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.nested_empty_return.consume", result)
            };
        }
        if !{
            let (mut evaluation, pass) =
                evaluate::<P, packet_seal::NestedDepth>(batch, run, || self.reader_at(at), self.depth);
            let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.nested_depth.consume", pass);
            self.reader_source(self.reader_at(at), sites::NESTED_DEPTH,
                WhatIfOutcome::Exact(pass), Some(u64::from(self.depth)), name::STOP_INDIRECT_DEPTH);
            pass
        } {
            let admit = {
                let mut evaluation = packet_seal::begin::<P>(
                    batch, run, || self.reader_at(at), packet_seal::NestedDepthReturn::ROW, packet_seal::NestedDepthReturn::FACTS,
                );
                let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.nested_depth_return.taken", false);
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.nested_depth_return.consume", result)
            };
            self.stop_range(name::STOP_INDIRECT_DEPTH, at, base, 4 * u64::from(size));
            return admit;
        }
        true
    }

    /// `kind`: 0 a title submission's buffer, 1 an indirect buffer (the trace's record kinds).
    fn walk(&mut self, addr: u64, size: u32, kind: u32) {
        let empty = self.sealed_guard(addr, ReaderGuard::WalkSize(size));
        if self.reader_selector(addr, sites::WALK_SIZE, empty, u64::from(size), "empty_command_buffer") {
            return;
        }
        let command = self.reader_at(addr);
        let mapped = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::WalkMapped(&*self.host, addr, 4 * u64::from(size)));
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let why = if kind == 0 { name::STOP_BUFFER_UNREADABLE } else { name::STOP_INDIRECT_UNREADABLE };
            self.reader_check(addr, sites::WALK_MAPPED, mapped, u64::from(size), why);
        }
        if !mapped {
            let root = self.sealed_guard(addr, ReaderGuard::WalkRoot(kind));
            let why = if root { name::STOP_BUFFER_UNREADABLE } else { name::STOP_INDIRECT_UNREADABLE };
            self.reader_selector(addr, sites::WALK_UNMAPPED_STOP, root, u64::from(kind), "unreadable_submission_root");
            self.stop_range(why, addr, addr, 4 * u64::from(size));
            return;
        }
        self.depth += 1;
        let host = self.host.clone();
        let tracing = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::WalkTracing(self.trace.as_deref()));
        let tracing = self.reader_selector(addr, sites::WALK_TRACING, tracing, u64::from(size), "record_command_trace");
        let mut cur = addr;
        let mut end = addr + 4 * size as u64;
        #[cfg(test)]
        let recorded = match super::resource::fixtures::joined::commands::fetch(&*host, kind == 0, addr, size) {
            Ok(words) => words,
            Err(why) => {
                self.stop_range(why, addr, addr, end - addr);
                self.depth -= 1;
                return;
            }
        };
        let copies_host = Fetched::copies(&*host, addr, size, tracing);
        #[cfg(test)]
        let copies_host = recorded.is_none() && copies_host;
        let ready = !copies_host || self.before_cpu_read(addr, 4 * size as u64);
        let ready = self.sealed_guard(addr, ReaderGuard::WalkPrefetch(ready));
        if !self.reader_check(addr, sites::WALK_PREFETCH, ready, u64::from(size), "stream_prefetch_unavailable") {
            self.what_if_suffix(addr, end - addr, "stream_prefetch_unavailable");
            self.depth -= 1;
            return;
        }
        let fetch_from_host = || Fetched::new(&*host, addr, size, tracing);
        #[cfg(test)]
        let mut f = recorded.map_or_else(fetch_from_host, |words| Fetched { base: addr, words });
        #[cfg(not(test))]
        let mut f = fetch_from_host();
        let previous_buffer = std::mem::replace(
            &mut self.command_buffer,
            GuestRange { base: addr, len: end - addr },
        );
        // The trace's copy of the buffer (a REWIND moves the walk to live memory; the copy stays).
        let copy_trace = self.sealed_guard(addr, ReaderGuard::WalkTraceCopy(tracing));
        let mut rec = self.reader_selector(addr, sites::WALK_TRACE_COPY, copy_trace, u64::from(size), "copy_command_trace")
            .then(|| f.clone());
        let mut rec_kind = kind;
        let mut extent = end;
        // Buffers left behind by a chain, written to the trace when this walk ends (children first).
        let mut left: Vec<(Fetched, u32, u64)> = Vec::new();
        let spine = self.spine.clone();
        loop {
            let done = self.sealed_guard(cur, ReaderGuard::WalkDone(cur, end, self.abandon, &*host));
            if self.reader_selector(cur, sites::WALK_DONE, done, cur, "finish_command_buffer") {
                if <D::WhatIf as WhatIfPolicy>::ENABLED && cur < end {
                    self.what_if_suffix(cur, end - cur, "stream_walk_abandoned");
                }
                break;
            }
            // Lane S: at every packet boundary, serve another queue's request to submit what this queue holds.
            self.reader_selector(cur, sites::WALK_SPINE, spine.is_some(), cur, "poll_submission_spine");
            if let Some((s, slot)) = &spine {
                let polled = s.poll_request(*slot);
                if let Err(Stop(n)) = polled {
                    self.reader_check(cur, sites::WALK_SPINE_POLL, false, cur, n);
                    self.stop_range(n, cur, cur, end - cur);
                    break;
                }
                self.reader_check(cur, sites::WALK_SPINE_POLL, true, cur, "-");
            }
            let valid = self.sealed_guard(cur, ReaderGuard::WalkHeaderValid(&*host, cur));
            if !self.reader_check(cur, sites::WALK_HEADER_VALID, valid, cur, name::STOP_POINTER_OUTSIDE_MEMORY) {
                self.stop_range(name::STOP_POINTER_OUTSIDE_MEMORY, cur, cur, end - cur);
                break;
            }
            let fetched_end = f.base + 4 * f.words.len() as u64;
            let ready = cur >= f.base && cur < fetched_end || self.before_cpu_read(cur, 4);
            let ready = self.sealed_guard(cur, ReaderGuard::WalkHeaderProof(ready));
            if !self.reader_check(cur, sites::WALK_HEADER_PROOF, ready, cur, "stream_header_unavailable") {
                self.what_if_suffix(cur, end - cur, "stream_header_unavailable");
                break;
            }
            let h = f.rd(&*host, cur);
            let packet_type = h >> 30;
            self.reader_check(cur, sites::WALK_HEADER_TYPE, packet_type != 1, u64::from(packet_type), name::STOP_BAD_HEADER);
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                self.reader_selector(cur, sites::WALK_TYPE2_CONTINUE, packet_type == 2, u64::from(h), "continue_after_type2");
                self.reader_selector(cur, sites::WALK_TYPE0_CONTINUE, packet_type == 0, u64::from(h), "continue_after_type0");
                let reason = match packet_type {
                    2 => "type2_filler",
                    3 if header_only_nop(h) => "header_only_nop",
                    _ => "packet_not_filler_or_nop",
                };
                self.reader_rule_predicate(cur, TranslationCheck::ReaderNoop, packet_type == 2 || packet_type == 3 && header_only_nop(h), u64::from(h), reason);
            }
            match self.sealed_header(cur, h) {
                fixtrreadb::Header::Counted => {}
                // A type-2 filler: one dword.
                fixtrreadb::Header::Filler => {
                    cur += 4;
                    continue;
                }
                // Type 0: a base register and (count + 1) values; skipped by name.
                fixtrreadb::Header::Type0 => {
                    let dwords = counted_dwords((h >> 16) & 0x3fff);
                    self.skips.note(name::TYPE0_PACKET);
                    let report = self.sealed_guard(cur, ReaderGuard::WalkType0Policy(D::ENABLED));
                    if self.reader_static(cur, sites::WALK_TYPE0_POLICY, report, u64::from(h), "what_if_enables_replay_diagnostics") {
                        self.replay_unindexed_finding(name::TYPE0_PACKET, NO_DETAIL);
                    }
                    if <D::WhatIf as WhatIfPolicy>::ENABLED
                        && packet_extent(Some(dwords), end - cur) == PacketExtent::Truncated {
                        self.what_if_suffix(cur, end - cur, name::TYPE0_PACKET);
                    }
                    cur += 4 * dwords;
                    continue;
                }
                // Type 1 has no sourced extent. The same extent decision
                // that gates type 3 stops here without reading a payload.
                fixtrreadb::Header::HeaderOnly => {
                    self.reader_selector(cur, sites::WALK_NOP, true, 0x3fff, "header_only_nop");
                    cur += 4;
                    continue;
                }
                fixtrreadb::Header::Undefined => {
                    if self.check_packet_extent(cur, None, end - cur) == PacketExtent::Unknown {
                        super::lr::host::command_probe::bad_header(self.reader_at(cur), h, cur >= f.base && cur < fetched_end);
                        self.stop_range(name::STOP_BAD_HEADER, cur, cur, end - cur);
                        break;
                    }
                    unreachable!("type 1 cannot supply an extent");
                }
            }
            let count = (h >> 16) & 0x3FFF;
            let opcode = (h >> 8) & 0xFF;
            self.reader_selector(cur, sites::WALK_NOP, false, u64::from(count), "header_only_nop");
            let dwords = counted_dwords(count);
            let n = dwords - 1; // payload dwords
            let next = cur + 4 * dwords;
            // A packet whose payload passes the end of its range (a submission's buffer, an indirect buffer, a chained buffer) is not run:
            // named `packet_past_range_end:<op>` (no allowance for padding or trailing packets), the buffer's walk ends. A packet that also
            // leaves guest memory stays the stop `packet_overruns_its_buffer`. The one compare is the one that was already made.
            if self.check_packet_extent(cur, Some(dwords), end - cur) == PacketExtent::Truncated {
                self.shadow_short_payload(cur, opcode, n, &f);
                let valid = self.sealed_guard(cur, ReaderGuard::WalkOverrunValid(&*host, cur, 4 * dwords));
                if self.reader_check(cur, sites::WALK_OVERRUN_VALID, valid, cur, name::STOP_PACKET_OVERRUN) {
                    self.skips.note_detail(name::PACKET_PAST_RANGE_END, opcode);
                    let report = self.sealed_guard(cur, ReaderGuard::WalkOverrunPolicy(D::ENABLED));
                    if self.reader_static(cur, sites::WALK_OVERRUN_POLICY, report, u64::from(opcode), "what_if_enables_replay_diagnostics") {
                        self.replay_unindexed_finding(name::PACKET_PAST_RANGE_END, opcode);
                    }
                    let tail = self.sealed_guard(cur, ReaderGuard::WalkTailPolicy(<D::WhatIf as WhatIfPolicy>::ENABLED));
                    if self.reader_static(cur, sites::WALK_TAIL_POLICY, tail, end - cur, "what_if_replay_only") {
                        self.what_if_suffix(cur, end - cur, name::PACKET_PAST_RANGE_END);
                    }
                } else {
                    self.stop_range(name::STOP_PACKET_OVERRUN, cur, cur, end - cur);
                }
                break;
            }
            let valid = self.sealed_guard(cur, ReaderGuard::WalkPacketValid(&*host, cur, 4 * dwords));
            if !self.reader_check(cur, sites::WALK_PACKET_VALID, valid, cur, name::STOP_PACKET_OVERRUN) {
                self.shadow_short_payload(cur, opcode, n, &f);
                self.stop_range(name::STOP_PACKET_OVERRUN, cur, cur, end - cur);
                break;
            }
            self.counts.packets += 1;
            self.cur_packet = cur;
            let at = cur;
            // A packet of a buffer read as it executes: its payload read in place when the host gives it as one view
            // (every handler takes its arguments before it waits, so no copy is needed).
            let read_from = (cur + 4).max(fetched_end);
            let ready = read_from >= next || self.before_cpu_read(read_from, next - read_from);
            let ready = self.sealed_guard(cur, ReaderGuard::WalkPayloadProof(ready));
            if !self.reader_check(cur, sites::WALK_PAYLOAD_PROOF, ready, read_from, "stream_payload_unavailable") {
                self.shadow_short_payload(cur, opcode, n, &f);
                if <D::WhatIf as WhatIfPolicy>::ENABLED {
                    self.what_if_suffix(cur, end - cur, "stream_payload_unavailable");
                }
                break;
            }
            let command = self.reader_at(at);
            let offers_view = self.sealed_guard(cur, ReaderGuard::WalkViewOffer(&f.words));
            self.reader_selector(cur, sites::WALK_VIEW_OFFER, offers_view, n, "request_host_view");
            let view = if offers_view { host.view(cur + 4, n) } else { None };
            let has_view = self.sealed_guard(cur, ReaderGuard::WalkViewRoute(&view));
            self.reader_selector(cur, sites::WALK_VIEW_ROUTE, has_view, n, "read_host_view");
            let reads = <D::WhatIf as WhatIfPolicy>::ENABLED.then(|| std::cell::RefCell::new(Vec::new()));
            let seal = <D::WhatIf as WhatIfPolicy>::ENABLED
                .then(|| fixtrreadb::PayloadSeals::new(self.hook.as_deref_mut(), command));
            let remember = |visit| {
                if let Some((reads, visit)) = reads.as_ref().zip(visit) {
                    reads.borrow_mut().push(visit);
                }
            };
            let flow = if has_view {
                let v = view.expect("sealed host view is present");
                if <D::WhatIf as WhatIfPolicy>::ENABLED {
                    // Host::view covers all n payload dwords. Every index
                    // below n uses the view; the remaining indices fall
                    // back to the existing fetch path for that argument.
                    self.what_if_reader(at, TranslationCheck::Site(sites::WALK_VIEW_INDEX),
                        WhatIfOutcome::Interval { pass_through: n as u32 - 1 },
                        Some(n), "host_view_exact_payload_length");
                }
                let p = |i| Self::sealed_view_word(i, &v, || f.rd(&*host, at + 4 * (1 + i)), &remember, seal.as_ref());
                self.packet(opcode, h, at, n, &p)
            } else {
                // The packet as the CP fetches it on reaching it, before it executes: handlers that
                // wait read their arguments as fetched, not as the title rewrote the buffer meanwhile.
                let mut pk = [0u32; PACKET_FETCH];
                let fetch = self.sealed_guard(cur, ReaderGuard::WalkFetchCount(&f.words));
                let fetched = if fetch { (n as usize).min(PACKET_FETCH) } else { 0 };
                self.reader_selector(cur, sites::WALK_FETCH_COUNT, fetched != 0, fetched as u64, "fetch_packet_prefix");
                for (i, w) in pk.iter_mut().enumerate().take(fetched) {
                    *w = host.rd32(cur + 4 * (1 + i as u64));
                }
                let p = |i: u64| {
                    let (inside, visit) = Self::payload_contains(i, fetched, sites::WALK_FETCH_INDEX, seal.as_ref());
                    remember(visit);
                    if inside { pk[i as usize] } else { f.rd(&*host, at + 4 * (1 + i)) }
                };
                self.packet(opcode, h, at, n, &p)
            };
            if let Some(seal) = seal {
                seal.finish(self.hook.as_deref_mut());
            }
            if let Some((reads, hook)) = reads.zip(self.hook.as_mut()) {
                for visit in reads.into_inner() {
                    hook.what_if_reader_predicate(command, visit);
                }
            }
            let rewind = self.sealed_guard(at, ReaderGuard::WalkRewind(opcode, self.abandon));
            self.reader_selector(at, sites::WALK_REWIND, rewind, u64::from(opcode), "read_after_rewind_from_host");
            if rewind {
                // The CPU streams packets behind a REWIND: read them live.
                #[cfg(test)]
                if next < end && !f.words.is_empty() {
                    super::resource::fixtures::joined::commands::note_live_tail(next, end);
                }
                f = Fetched::live(next);
            }
            if <D::WhatIf as WhatIfPolicy>::ENABLED {
                self.reader_selector(at, sites::WALK_STOP_BREAK, matches!(flow, Flow::Stop), next, "leave_stopped_packet");
            }
            match self.sealed_flow(at, flow) {
                Flow::Next => {
                    self.reader_disposition(command, sites::WALK_FLOW, "next_packet", next);
                    cur = next;
                }
                Flow::Skip(d) => {
                    self.reader_disposition(command, sites::WALK_FLOW, "skip_dwords", u64::from(d));
                    cur = next + 4 * d as u64;
                }
                Flow::Chain(a, s) => {
                    self.reader_disposition(command, sites::WALK_FLOW, "chain_buffer", a);
                    let mapped = self.sealed_guard(at, ReaderGuard::WalkChainMapped(&*host, a, 4 * u64::from(s)));
                    if !self.reader_check(at, sites::WALK_CHAIN_MAPPED, mapped, a, name::STOP_INDIRECT_UNREADABLE) {
                        self.stop_range(name::STOP_INDIRECT_UNREADABLE, a, a, 4 * u64::from(s));
                        break;
                    }
                    let caller_trace = self.sealed_guard(at, ReaderGuard::WalkChainTraceOut(&rec));
                    self.reader_selector(at, sites::WALK_CHAIN_TRACE_OUT, caller_trace, extent, "keep_caller_trace");
                    if caller_trace {
                        let r = rec.take().expect("sealed caller trace is present");
                        left.push((r, rec_kind, extent));
                    }
                    cur = a;
                    end = a + 4 * s as u64;
                    extent = end;
                    #[cfg(test)]
                    let recorded = match super::resource::fixtures::joined::commands::fetch(&*host, false, a, s) {
                        Ok(words) => words,
                        Err(why) => {
                            self.stop_range(why, a, a, end - a);
                            break;
                        }
                    };
                    let copies_host = Fetched::copies(&*host, a, s, tracing);
                    #[cfg(test)]
                    let copies_host = recorded.is_none() && copies_host;
                    let ready = !copies_host || self.before_cpu_read(a, 4 * s as u64);
                    let ready = self.sealed_guard(at, ReaderGuard::WalkChainPrefetch(ready));
                    if !self.reader_check(at, sites::WALK_CHAIN_PREFETCH, ready, a, "stream_chain_prefetch_unavailable") {
                        self.what_if_suffix(a, 4 * u64::from(s), "stream_chain_prefetch_unavailable");
                        break;
                    }
                    let fetch_from_host = || Fetched::new(&*host, a, s, tracing);
                    #[cfg(test)]
                    {
                        f = recorded.map_or_else(fetch_from_host, |words| Fetched { base: a, words });
                    }
                    #[cfg(not(test))]
                    {
                        f = fetch_from_host();
                    }
                    self.command_buffer = GuestRange { base: a, len: end - a };
                    let record = self.sealed_guard(at, ReaderGuard::WalkChainTraceIn(tracing));
                    rec = self.reader_selector(at, sites::WALK_CHAIN_TRACE_IN, record, a, "record_chain_trace")
                        .then(|| f.clone());
                    rec_kind = 1;
                }
                Flow::Stop => {
                    self.reader_disposition(command, sites::WALK_FLOW, "stop_buffer", next);
                    self.what_if_suffix(next, end - next, "stream_stopped_at_packet");
                    break;
                }
            }
        }
        let record = self.sealed_guard(cur, ReaderGuard::WalkTraceOut(&rec));
        self.reader_selector(cur, sites::WALK_TRACE_OUT, record, extent, "finish_buffer_trace");
        if record {
            let r = rec.take().expect("sealed final trace is present");
            left.push((r, rec_kind, extent));
        }
        // The submission's own buffer last: a replay applies the indirect buffers it reaches first.
        left.sort_by_key(|l| l.1 == 0);
        for (r, k, e) in &left {
            self.record(r, *k, *e, &*host);
        }
        self.command_buffer = previous_buffer;
        self.depth -= 1;
    }

    /// Writes the buffer's words (and what the walk read past its end) to the trace.
    fn record(&self, f: &Fetched, kind: u32, extent: u64, host: &dyn Host) {
        let Some(t) = self.trace.as_ref().filter(|t| t.active()) else { return };
        let dwords = ((extent.saturating_sub(f.base) / 4) as usize).max(f.words.len());
        if dwords == 0 || !host.valid(f.base, 4 * dwords as u64) {
            return;
        }
        let words: Vec<u32> = (0..dwords as u64).map(|i| f.rd(host, f.base + 4 * i)).collect();
        t.record(self.queue, kind, f.base, &words);
    }

    // -----------------------------------------------------------------------------------------
    // Packets
    // -----------------------------------------------------------------------------------------

    /// One packet. A packet that carries the predicate bit under a SET_PREDICATION (and is not a draw or dispatch, which test it) is applied as
    /// if it had none, so whether it ran is not known: the registers it writes keep the value and lose their proof bit (`Regs::unproven_writes`).
    /// Cost: one compare and two stores per packet.
    fn packet(&mut self, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32) -> Flow {
        if <D::WhatIf as WhatIfPolicy>::ENABLED
            && let Some((run, mut batch)) = self.begin_packet_witnesses()
        {
            let flow = self.packet_with::<SealOn>(&mut batch, Some(run), opcode, h, at, n, p);
            self.finish_packet_witnesses(run, batch);
            return flow;
        }
        self.packet_with::<SealOff>(&mut (), None, opcode, h, at, n, p)
    }

    #[inline(always)]
    fn packet_with<P: PacketPolicy>(
        &mut self,
        batch: &mut P::Batch,
        run: Option<SealRun>,
        opcode: u32,
        h: u32,
        at: u64,
        n: u64,
        p: &dyn Fn(u64) -> u32,
    ) -> Flow {
        self.regs.unproven_writes = {
            let (mut evaluation, result) =
                evaluate::<P, packet_seal::UnprovedWrites>(batch, run, || self.reader_at(at), (h, self.pred.is_some(), opcode));
            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_unprove.consume", result)
        };
        self.reader_source(self.reader_at(at), sites::PACKET_UNPROVE,
            WhatIfOutcome::Selector { taken: self.regs.unproven_writes, route: "write_unproved_registers" }, Some(u64::from(h)), "-");
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            // The replay queue installs its ledger hook during setup. Its
            // presence is a separate decision from the static WhatIf policy.
            let command = self.reader_at(at);
            if {
                let mut evaluation = packet_seal::begin::<P>(
                    batch, run, || command, packet_seal::PacketEntryHook::ROW, packet_seal::PacketEntryHook::FACTS,
                );
                let result = self.packet_entry_hook(&mut evaluation);
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_entry_hook.consume", result)
            } {
                self.reader_source(command, sites::PACKET_WHAT_IF, WhatIfOutcome::Policy { pass: true },
                    Some(u64::from(opcode)), "replay_queue_installs_ledger_hook");
                let predicated = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_seal::PacketPredicated>(batch, run, || self.reader_at(at), (h, self.pred.is_some()));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_ledger.consume", result)
                };
                self.hook.as_mut().unwrap().what_if_packet(command, opcode, h, n, predicated);
                self.reader_source(command, sites::PACKET_LEDGER,
                    WhatIfOutcome::Selector { taken: predicated, route: "packet_predicated" }, Some(u64::from(h)), "-");
            }
        }
        let previous = if {
            let (mut evaluation, result) =
                evaluate::<P, packet_seal::NoContext>(batch, run, || self.reader_at(at), D::ENABLED);
            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.no_context.consume", result)
        } {
            None
        } else {
            let command = At { queue: self.queue, submit: self.counts.submits, packet: at, seq: self.counts.packets };
            let current = {
                let mut evaluation = packet_seal::begin::<P>(
                    batch, run, || self.reader_at(at), packet_seal::SaveContext::ROW, packet_seal::SaveContext::FACTS,
                );
                let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.packet_save_context.yes", (command, opcode, !draw_or_dispatch(opcode)));
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_save_context.consume", result)
            };
            self.host.replay_cp_packet(Some(current));
            D::packet(&mut self.diagnostic_packet).replace(current)
        };
        let flow = self.packet_body::<P>(batch, run, opcode, h, at, n, p);
        let graphics_writes = self.regs.pending.take_graphics_program_writes();
        if graphics_writes != 0 {
            self.record_graphics_writes(at, n, graphics_writes);
        }
        let finish = {
            let mut evaluation = packet_seal::begin::<P>(
                batch, run, || D::packet(&mut self.diagnostic_packet).expect("WhatIf packet entry").0,
                packet_seal::PacketFinishPolicy::ROW, packet_seal::PacketFinishPolicy::FACTS,
            );
            let result = Self::packet_finish_enabled(&mut evaluation);
            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_finish_policy.consume", result)
        };
        if finish {
            let (command, selected_opcode, _) = D::packet(&mut self.diagnostic_packet).expect("WhatIf packet entry");
            let operand = u64::from(selected_opcode);
            self.reader_source(command, sites::PACKET_FINISH_POLICY, WhatIfOutcome::Policy { pass: finish },
                Some(operand), "what_if_replay_only");
            if {
                let mut evaluation = packet_seal::begin::<P>(
                    batch, run, || command, packet_seal::PacketFinishHook::ROW, packet_seal::PacketFinishHook::FACTS,
                );
                let result = self.packet_finish_hook(&mut evaluation);
                let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_finish_hook.consume", result);
                self.reader_source(command, sites::PACKET_FINISH_HOOK,
                    WhatIfOutcome::Selector { taken, route: "packet_end_hook" }, Some(operand), "-");
                taken
            } {
                self.hook.as_mut().expect("recorded hook").what_if_packet_end(
                    command, flow, (selected_opcode != opcode).then_some(selected_opcode));
            }
        }
        let restore = if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let (command, selected_opcode, _) = D::packet(&mut self.diagnostic_packet).expect("WhatIf packet entry");
            let restore = {
                let (mut evaluation, result) =
                    evaluate::<P, packet_seal::RestoreContext>(batch, run, || command, D::ENABLED);
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_restore_context.consume", result)
            };
            self.reader_source(command, sites::PACKET_RESTORE_CONTEXT, WhatIfOutcome::Policy { pass: restore },
                Some(u64::from(selected_opcode)), "what_if_enables_replay_diagnostics");
            restore
        } else {
            D::ENABLED
        };
        if restore {
            *D::packet(&mut self.diagnostic_packet) = previous;
            self.host.replay_cp_packet(previous);
        }
        self.regs.unproven_writes = false;
        flow
    }

    #[inline(always)]
    fn packet_entry_hook<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>) -> bool {
        if self.hook.is_some() {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_entry_hook.yes", true)
        } else {
            // Run-all acquires its packet evaluation from the installed hook.
            false
        }
    }

    #[inline(always)]
    fn packet_finish_enabled<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>) -> bool {
        if const { <D::WhatIf as WhatIfPolicy>::ENABLED } {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_finish_policy.yes", true)
        } else {
            false
        }
    }

    #[inline(always)]
    fn packet_finish_hook<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>) -> bool {
        if self.hook.is_some() {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_finish_hook.yes", true)
        } else {
            false
        }
    }

    #[inline(always)]
    fn short_packet_hook<P: EvaluationPolicy>(&self, evaluation: &mut Evaluation<'_, P>) -> bool {
        if self.hook.is_some() {
            rdna::decide!(P, evaluation, "translation.reader.packet.short_packet_hook.installed", true)
        } else {
            false
        }
    }

    #[inline(always)]
    fn packet_predicate_modelled<P: EvaluationPolicy>(
        &self,
        evaluation: &mut Evaluation<'_, P>,
        opcode: u32,
        header: u32,
        words: u64,
        p: &dyn Fn(u64) -> u32,
    ) -> bool {
        if header & 1 != 0 && self.pred.is_some() && !draw_or_dispatch(opcode) && !private_draw(opcode, words, p) {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_pred_unmodelled.no", false)
        } else {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_pred_unmodelled.yes", true)
        }
    }

    #[inline(always)]
    fn cond_exec_mapped<'a, P: EvaluationPolicy>(
        &mut self,
        batch: &'a mut P::Batch,
        run: Option<SealRun>,
        at: u64,
        address: u64,
    ) -> (Evaluation<'a, P>, Option<u64>) {
        let mut mapping = packet_seal::begin::<P>(
            batch, run, || self.reader_at(at), packet_seal::CondMapped::ROW, packet_seal::CondMapped::FACTS,
        );
        if self.host.mapped(address, 4) {
            let mapped = rdna::decide!(P, &mut mapping, "translation.reader.packet.cond_mapped.yes", true);
            self.adopt_cond_mapping(&mut mapping, at, address, mapped);
            drop(mapping);
            let mut read = packet_seal::begin::<P>(
                batch, run, || self.reader_at(at),
                packet_seal::CondMappedRead::ROW, packet_seal::CondMappedRead::FACTS,
            );
            let address = rdna::decide!(P, &mut read, "translation.reader.packet.cond_mapped_read.taken", Some(address));
            (read, address)
        } else {
            let mapped = rdna::decide!(P, &mut mapping, "translation.reader.packet.cond_mapped.no", false);
            self.adopt_cond_mapping(&mut mapping, at, address, mapped);
            drop(mapping);
            let mut read = packet_seal::begin::<P>(
                batch, run, || self.reader_at(at),
                packet_seal::CondMappedRead::ROW, packet_seal::CondMappedRead::FACTS,
            );
            let address = rdna::decide!(P, &mut read, "translation.reader.packet.cond_mapped_read.unmapped", None);
            (read, address)
        }
    }

    #[inline(always)]
    fn adopt_cond_mapping<P: EvaluationPolicy>(
        &mut self,
        evaluation: &mut Evaluation<'_, P>,
        at: u64,
        address: u64,
        mapped: bool,
    ) {
        let mapped = rdna::consume_decision!(P, evaluation, "translation.reader.packet.cond_mapped.consume", mapped);
        self.reader_source(self.reader_at(at), sites::COND_MAPPED,
            WhatIfOutcome::Exact(mapped), Some(address), name::COND_EXEC_UNREADABLE);
    }

    #[inline(always)]
    fn adopt_rewind_wait<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        result: Option<bool>,
    ) -> Option<bool> {
        rdna::consume_decision!(P, evaluation, "translation.reader.packet.rewind_wait.consume", result)
    }

    fn packet_body<P: PacketPolicy>(
        &mut self,
        batch: &mut P::Batch,
        run: Option<SealRun>,
        opcode: u32,
        h: u32,
        at: u64,
        n: u64,
        p: &dyn Fn(u64) -> u32,
    ) -> Flow {
        // A packet with fewer payload dwords than its opcode's minimum (`pm4_min::PAYLOAD_MIN`, PAL's packet sizes) is named
        // `packet_payload_short:<op>` and not run: its handler would read its arguments from the next packet. One table load and one compare.
        if !{
            let (mut evaluation, pass) =
                evaluate::<P, packet_seal::PayloadFits>(batch, run, || self.reader_at(at), (opcode, n));
            let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_size.consume", pass);
            self.reader_source(self.reader_at(at), sites::PACKET_SIZE,
                WhatIfOutcome::Exact(pass), Some(n), name::PACKET_PAYLOAD_SHORT);
            pass
        } {
            let flow = {
                let (mut evaluation, result) =
                    evaluate::<P, packet_seal::ShortPacketReturn>(batch, run, || self.reader_at(at), ());
                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.short_packet_return.consume", result)
            };
            self.skips.note_detail(name::PACKET_PAYLOAD_SHORT, opcode);
            if {
                let (mut evaluation, pass) =
                    evaluate::<P, packet_seal::ShortPacketPolicy>(batch, run, || self.reader_at(at), D::ENABLED);
                let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_short_policy.consume", pass);
                self.reader_source(self.reader_at(at), sites::PACKET_SHORT_POLICY,
                    WhatIfOutcome::Policy { pass }, Some(u64::from(opcode)), "what_if_enables_replay_diagnostics");
                pass
            } {
                if {
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::ShortDraw>(batch, run, || self.reader_at(at), opcode);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.short_draw.consume", pass);
                    self.reader_source(self.reader_at(at), sites::PACKET_SHORT_DRAW,
                        WhatIfOutcome::Policy { pass }, Some(u64::from(opcode)), "shared_minimum_never_excludes_draw_or_dispatch");
                    pass
                } {
                    self.replay_reader_skip(at, opcode, Some((name::PACKET_PAYLOAD_SHORT, opcode)));
                } else {
                    if {
                        let mut evaluation = packet_seal::ShortPacketHook::begin::<P>(
                            batch, run, || self.reader_at(at),
                            P::SEALED_EVALUATION && self.hook.as_ref().is_some_and(|hook| hook.supplies_short_packet_finding()),
                        );
                        let result = self.short_packet_hook(&mut evaluation);
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.short_packet_hook.consume", result)
                    } {
                        self.reader_source(self.reader_at(at), sites::PACKET_SHORT_OTHER,
                            WhatIfOutcome::Selector { taken: true, route: "short_cp_finding" }, Some(u64::from(opcode)), "-");
                        self.hook.as_mut().unwrap().replay_reader_finding(*D::packet(&mut self.diagnostic_packet), name::PACKET_PAYLOAD_SHORT, opcode);
                    }
                }
            }
            return flow;
        }
        // One compare per packet (the header's predicate bit); the rest only for a predicated packet. The reader tests the predicate for
        // draws and dispatches alone (`draw`, `dispatch`: `predication_not_applied`, then `draw_predicated` in the consumers): every
        // other packet is applied as if it had no predicate bit, so one that carries it under a SET_PREDICATION is named, with its opcode.
        if !{
            let mut evaluation =
                packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::PacketPredicate::ROW, packet_seal::PacketPredicate::FACTS);
            let pass = self.packet_predicate_modelled(&mut evaluation, opcode, h, n, p);
            let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_pred_unmodelled.consume", pass);
            self.reader_source(self.reader_at(at), sites::PACKET_PRED_UNMODELLED,
                WhatIfOutcome::Exact(pass), Some(u64::from(h)), name::PREDICATED_PACKET_UNMODELLED);
            pass
        } {
            self.note_skip_detail(name::PREDICATED_PACKET_UNMODELLED, opcode);
        }
        match opcode {
            op::NOP => {
                let n = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::Nop>(batch, run, || self.reader_at(at), n);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.nop.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "nop", encodings: None }, Some(u64::from(opcode)), "-");
                if {
                    let mut evaluation =
                        packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::PrivateMarker::ROW, packet_seal::PrivateMarker::FACTS);
                    let taken = private_marker(&mut evaluation, n, p);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.private_marker.consume", taken);
                    self.reader_source(self.reader_at(at), sites::PRIVATE_MARKER,
                        WhatIfOutcome::Selector { taken, route: "agc_private_packet" }, Some(n), "-");
                    taken
                } {
                    let (operation, words) = {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at),
                            packet_seal::PrivateInvocation::ROW, packet_seal::PrivateInvocation::FACTS,
                        );
                        let invocation = rdna::decide!(
                            P, &mut evaluation, "translation.reader.packet.private_invocation.taken", (p(1), n - 2),
                        );
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.private_invocation.consume", invocation)
                    };
                    if {
                        let (mut evaluation, taken) =
                            evaluate::<P, packet_seal::PrivateContext>(batch, run, || self.reader_at(at), (D::ENABLED, operation));
                        let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_private_context.consume", taken);
                        self.reader_source(self.reader_at(at), sites::PACKET_PRIVATE_CONTEXT,
                            WhatIfOutcome::Selector { taken, route: "retag_private_draw" }, Some(u64::from(operation)), "-");
                        taken
                    } {
                        let (_, kind, cp) = D::packet(&mut self.diagnostic_packet).as_mut().expect("counted packet");
                        *kind = operation;
                        *cp = false;
                    }
                    if P::SEALED_EVALUATION && operation == pop::BRANCH {
                        P::flush(self, batch, run);
                    }
                    return self.private(operation, h, at, words, &|i| p(2 + i));
                }
            }
            // PAL `PM4_PFP_SET_CONTEXT_REG` ordinal2: reg_offset 15:0, reserved1 31:16: a reserved bit set is a write this walk does not carry
            // out, named with the field. SET_CONTEXT_REG_INDEX (0x6A) is in PAL's opcode list only, no packet struct defines its words: every
            // such packet is named and writes nothing (as `reg_index_unmodelled` already does for the SH and UCONFIG forms).
            op::SET_CONTEXT_REG => {
                let offset = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetContextReg>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_context_reg.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_context_reg", encodings: None }, Some(u64::from(opcode)), "-");
                if !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::ContextReserved>(batch, run, || self.reader_at(at), offset);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_reserved.consume", pass);
                    self.reader_source(self.reader_at(at), sites::CONTEXT_RESERVED,
                        WhatIfOutcome::Exact(pass), Some(u64::from(offset)), name::REG_INDEX_UNMODELLED);
                    pass
                } {
                    self.note_skip_detail(name::REG_INDEX_UNMODELLED, pm4_min::CTX_RESERVED_DETAIL | p(0) >> 16);
                } else {
                    self.set_range(Space::Ctx, {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at), packet_seal::ContextWrite::ROW, packet_seal::ContextWrite::FACTS,
                        );
                        let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.context_write.taken", p(0));
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_write.consume", result)
                    }, n, p);
                }
            }
            op::SET_CONTEXT_REG_INDEX => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetContextRegIndex>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_context_reg_index.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_context_reg_index", encodings: None }, Some(u64::from(opcode)), "-");
                self.note_skip_detail(name::REG_INDEX_UNMODELLED, pm4_min::CTX_INDEX_FORM_DETAIL | selected >> 16)
            }
            // PAL `PM4_ME_SET_SH_REG` / `PM4_MEC_SET_SH_REG` ordinal2: reg_offset 15:0, vmid_shift 27:23 (compute engine), index 31:28 (1 insert_vmid,
            // 3 apply_kmd_cu_and_mask: the value is changed by the driver's CU mask or a VMID): any of those bits set is a write this walk does not
            // carry out, named with the field above bit 22.
            op::SET_SH_REG | op::SET_SH_REG_INDEX => {
                let offset = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetShRegisters>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_sh_registers.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_sh_registers", encodings: None }, Some(u64::from(opcode)), "-");
                if self.live.is_some() && offset >> 16 != 0 {
                    self.set_live_indexed_sh(opcode, offset, n, p);
                    return Flow::Next;
                }
                if !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::ShaderReserved>(batch, run, || self.reader_at(at), offset);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.sh_reserved.consume", pass);
                    self.reader_source(self.reader_at(at), sites::SH_RESERVED,
                        WhatIfOutcome::Exact(pass), Some(u64::from(offset)), name::REG_INDEX_UNMODELLED);
                    pass
                } {
                    self.note_skip_detail(name::REG_INDEX_UNMODELLED, p(0) >> 23);
                    // The registers it would write take values this walk does not compute: they are not proven.
                    let first = p(0) & 0xFFFF;
                    let count = n.saturating_sub(1);
                    if {
                        let mut evaluation =
                            packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::ShaderRun::ROW, packet_seal::ShaderRun::FACTS);
                        let pass = self.regs.run_fits_with(&mut evaluation, Space::Sh, first, count);
                        let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.sh_run.consume", pass);
                        self.reader_source(self.reader_at(at), sites::SH_RUN,
                            WhatIfOutcome::Exact(pass), Some(u64::from(first)), name::REG_BEYOND_FILE);
                        pass
                    } {
                        self.regs.unprove_range(Space::Sh, first, count as u32);
                    }
                } else {
                    self.set_range(Space::Sh, {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at), packet_seal::ShaderWrite::ROW, packet_seal::ShaderWrite::FACTS,
                        );
                        let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.shader_write.taken", p(0) & 0xFFFF);
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.shader_write.consume", result)
                    }, n, p);
                }
            }
            // PAL `PM4_ME_SET_UCONFIG_REG` / `PM4_PFP_SET_UCONFIG_REG` ordinal2: reg_offset 15:0, reserved1 31:16: as for SET_CONTEXT_REG.
            op::SET_UCONFIG_REG => {
                let offset = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetUconfigReg>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_uconfig_reg.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_uconfig_reg", encodings: None }, Some(u64::from(opcode)), "-");
                if !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::UconfigReserved>(batch, run, || self.reader_at(at), offset);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.uconfig_reserved.consume", pass);
                    self.reader_source(self.reader_at(at), sites::UCONFIG_RESERVED,
                        WhatIfOutcome::Exact(pass), Some(u64::from(offset)), name::REG_INDEX_UNMODELLED);
                    pass
                } {
                    self.note_skip_detail(name::REG_INDEX_UNMODELLED, p(0) >> 16);
                } else {
                    self.set_range(Space::Uc, {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at), packet_seal::UconfigWrite::ROW, packet_seal::UconfigWrite::FACTS,
                        );
                        let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.uconfig_write.taken", p(0));
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.uconfig_write.consume", result)
                    }, n, p);
                }
            }
            // PAL `PFP_SET_UCONFIG_REG_INDEX_index_enum`: 0 default, 2 index_type (the register VGT_INDEX_TYPE, written like INDEX_TYPE), 3
            // num_instances (the register is VGT_NUM_INSTANCES: the reader's instance count is set as NUM_INSTANCES sets it); another index is named.
            // `PM4_PFP_SET_UCONFIG_REG_INDEX` ordinal2 (gfx9_plus_merged_f32_pfp_pm4_packets.h): reg_offset 15:0, reserved1 27:16, index 31:28. A bit set in
            // reserved1 is a write this walk does not carry out: named with the field (dword 1 bits 27:16), nothing written, whatever the index.
            // Cost: one mask test per SET_UCONFIG_REG_INDEX.
            op::SET_UCONFIG_REG_INDEX if {
                let offset = p(0);
                !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::UconfigIndexReserved>(batch, run, || self.reader_at(at), offset);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.uconfig_index_reserved.consume", pass);
                    self.reader_source(self.reader_at(at), sites::UCONFIG_INDEX_RESERVED,
                        WhatIfOutcome::Exact(pass), Some(u64::from(offset)), name::REG_INDEX_UNMODELLED);
                    pass
                }
            } => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetUconfigRegIndexReserved>(batch, run, || self.reader_at(at), (p(0) >> 16) & 0xFFF);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_uconfig_reg_index_reserved.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_uconfig_reg_index_reserved", encodings: None }, Some(u64::from(opcode)), "-");
                self.note_skip_detail(name::REG_INDEX_UNMODELLED, selected);
            }
            op::SET_UCONFIG_REG_INDEX => {
                let index = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetUconfigRegIndex>(batch, run, || self.reader_at(at), p(0) >> 28);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_uconfig_reg_index.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_uconfig_reg_index", encodings: None }, Some(u64::from(opcode)), "-");
                let route = {
                    let (mut evaluation, route) =
                        evaluate::<P, packet_seal::UconfigIndex>(batch, run, || self.reader_at(at), index);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.uconfig_index.consume", route)
                };
                self.reader_source(self.reader_at(at), sites::UCONFIG_INDEX,
                    WhatIfOutcome::Exact(!matches!(route, packet_seal::IndexedWrite::Refused(_))),
                    Some(u64::from(index)), name::REG_INDEX_UNMODELLED);
                match route {
                packet_seal::IndexedWrite::Register => {
                    self.set_range(Space::Uc, p(0) & 0xFFFF, n, p);
                }
                packet_seal::IndexedWrite::Instances => {
                    if {
                        let mut evaluation =
                            packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::WriteInstances::ROW, packet_seal::WriteInstances::FACTS);
                        let taken = self.set_instance_range(&mut evaluation, p(0) & 0xFFFF, n, p);
                        let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.packet_uc_instances.consume", taken);
                        self.reader_source(self.reader_at(at), sites::PACKET_UC_INSTANCES,
                            WhatIfOutcome::Selector { taken, route: "write_instance_count" }, Some(n), "-");
                        taken
                    } {
                        self.num_instances = p(1).max(1);
                        self.num_instances_set = true;
                    }
                }
                packet_seal::IndexedWrite::Refused(other) => {
                    self.note_skip_detail(name::REG_INDEX_UNMODELLED, other);
                    if self.live.is_some() {
                        return Flow::Next;
                    }
                    let first = p(0) & 0xFFFF;
                    let count = n.saturating_sub(1);
                    if {
                        let mut evaluation =
                            packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::UconfigIndexRun::ROW, packet_seal::UconfigIndexRun::FACTS);
                        let pass = self.regs.run_fits_with(&mut evaluation, Space::Uc, first, count);
                        let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.uconfig_index_run.consume", pass);
                        self.reader_source(self.reader_at(at), sites::UCONFIG_INDEX_RUN,
                            WhatIfOutcome::Exact(pass), Some(u64::from(first)), name::REG_BEYOND_FILE);
                        pass
                    } {
                        self.regs.unprove_range(Space::Uc, first, count as u32);
                    }
                }
                }
            }
            // (The config registers are in none of the three files.)
            op::SET_CONFIG_REG => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetConfigReg>(batch, run, || self.reader_at(at), name::SET_CONFIG_REG);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_config_reg.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_config_reg", encodings: None }, Some(u64::from(opcode)), "-");
                self.note_skip(selected)
            }
            // PAL `PM4_PFP_SET_SH_REG_OFFSET` has reg_offset (ordinal2 15:0) and an offset into a buffer, and no register count: which SH
            // registers it writes is not defined by the packet, so none of them is proven afterwards.
            op::SET_SH_REG_OFFSET => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetShRegOffset>(batch, run, || self.reader_at(at), name::SET_SH_REG_OFFSET);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_sh_reg_offset.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_sh_reg_offset", encodings: None }, Some(u64::from(opcode)), "-");
                if self.live.is_some() {
                    self.carry_sh_offset(n, p);
                    return Flow::Next;
                }
                self.note_skip(selected);
                self.regs.unprove(Space::Sh);
            }
            // The AGC layout supplies an address and a pair count. PAL's four-dword direct layout
            // supplies an address, the first register offset and the number of contiguous values.
            op::LOAD_CONTEXT_REG_INDEX => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::LoadContextRegIndex>(batch, run, || self.reader_at(at), Space::Ctx);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.load_context_reg_index.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "load_context_reg_index", encodings: None }, Some(u64::from(opcode)), "-");
                self.load_packet(selected, h, n, p)
            }
            op::LOAD_SH_REG_INDEX => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::LoadShRegIndex>(batch, run, || self.reader_at(at), Space::Sh);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.load_sh_reg_index.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "load_sh_reg_index", encodings: None }, Some(u64::from(opcode)), "-");
                self.load_packet(selected, h, n, p)
            }
            op::LOAD_UCONFIG_REG => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::LoadUconfigReg>(batch, run, || self.reader_at(at), Space::Uc);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.load_uconfig_reg.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "load_uconfig_reg", encodings: None }, Some(u64::from(opcode)), "-");
                self.load_packet(selected, h, n, p)
            }
            op::LOAD_CONTEXT_REG | op::LOAD_SH_REG if self.live.is_some() => {
                let space = if opcode == op::LOAD_CONTEXT_REG { Space::Ctx } else { Space::Sh };
                self.load_live_register_ranges(space, n, p);
            }
            LOAD_UCONFIG_REG_INDEX if self.live.is_some() => {
                self.load_live_register_index(Space::Uc, h, n, p);
            }
            // PAL `PFP_CLEAR_STATE_cmd_enum`: 0 clear_state, 1 push_state, 2 pop_state, 3 push_clear_state (the same four operations as the
            // private CONTEXT_STATE packet); the field is bits 3:0 of the one payload dword. Another value is named, nothing is done.
            op::CLEAR_STATE => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::ClearState>(batch, run, || self.reader_at(at), p(0) & 0xF);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.clear_state.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "clear_state", encodings: None }, Some(u64::from(opcode)), "-");
                self.context_state(selected, name::CLEAR_STATE_CMD_UNKNOWN)
            }
            op::PFP_SYNC_ME => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::PfpSyncMe>(batch, run, || self.reader_at(at), Flow::Next);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.pfp_sync_me.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "pfp_sync_me", encodings: None }, Some(u64::from(opcode)), "-");
                return selected;
            }
            // PAL `PM4_ME_CONTEXT_CONTROL`: dword 1 the load enables, dword 2 the shadow enables (what the CP loads and saves across a context switch
            // with a shadow area). All zero is a packet that does nothing; any bit set asks for a load or shadow of register state that is not modelled.
            op::CONTEXT_CONTROL => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::ContextControl>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.context_control.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "context_control", encodings: None }, Some(u64::from(opcode)), "-");
                if self.live.is_some() {
                    self.live_context_control(selected, p(1));
                    return Flow::Next;
                }
                if !{
                    let mut evaluation =
                        packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::ContextShadow::ROW, packet_seal::ContextShadow::FACTS);
                    let pass = context_shadow_supported(&mut evaluation, selected, n, p);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_shadow.consume", pass);
                    self.reader_source(self.reader_at(at), sites::CONTEXT_SHADOW,
                        WhatIfOutcome::Exact(pass), Some(u64::from(!pass)), name::CONTEXT_CONTROL_BITS_UNMODELLED);
                    pass
                } {
                    self.note_skip(name::CONTEXT_CONTROL_BITS_UNMODELLED);
                }
                // PM4_ME_CONTEXT_CONTROL ordinal2: load_per_context_state bit 1, load_global_uconfig bit 15, load_gfx_sh_regs bit 16,
                // load_cs_sh_regs bit 24 (the load of a register file from the shadow area: the values are not known). The shadow enables
                // (ordinal3) only save, and change no register.
                let load = p(0);
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::LoadContext>(batch, run, || self.reader_at(at), load);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_load_ctx.consume", taken);
                    self.reader_source(self.reader_at(at), sites::CONTEXT_LOAD_CTX,
                        WhatIfOutcome::Selector { taken, route: "context_shadow_load_ctx" }, Some(u64::from(load)), "-");
                    taken
                } {
                    self.regs.unprove(Space::Ctx);
                }
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::LoadShader>(batch, run, || self.reader_at(at), load);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_load_sh.consume", taken);
                    self.reader_source(self.reader_at(at), sites::CONTEXT_LOAD_SH,
                        WhatIfOutcome::Selector { taken, route: "context_shadow_load_sh" }, Some(u64::from(load)), "-");
                    taken
                } {
                    self.regs.unprove(Space::Sh);
                }
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::LoadUconfig>(batch, run, || self.reader_at(at), load);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.context_load_uc.consume", taken);
                    self.reader_source(self.reader_at(at), sites::CONTEXT_LOAD_UC,
                        WhatIfOutcome::Selector { taken, route: "context_shadow_load_uc" }, Some(u64::from(load)), "-");
                    taken
                } {
                    self.regs.unprove(Space::Uc);
                }
            }
            // Partial flushes, cache actions and acquires order GPU work; none runs here.
            op::ACQUIRE_MEM => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::AcquireMem>(batch, run, || self.reader_at(at), 1);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.acquire_mem.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "acquire_mem", encodings: None }, Some(u64::from(opcode)), "-");
                self.counts.events += selected
            }
            op::EVENT_WRITE => {
                self.counts.events += 1;
                // Bits 5:0 of the first payload dword are the event type, bits 11:8 the event index (PAL `PM4_ME_EVENT_WRITE`,
                // ordinal2 `event_type : 6`, `reserved1 : 2`, `event_index : 4`).
                let first = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::EventWrite>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.event_write.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "event_write", encodings: None }, Some(u64::from(opcode)), "-");
                let event = first & 0x3F;
                let index = (first >> 8) & 0xF;
                let mut named = true;
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::OcclusionEvent>(batch, run, || self.reader_at(at), event);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_occlusion.consume", taken);
                    self.reader_source(self.reader_at(at), sites::EVENT_OCCLUSION,
                        WhatIfOutcome::Selector { taken, route: "occlusion_event" }, Some(u64::from(event)), "-");
                    taken
                } {
                    self.note_skip_detail(name::OCCLUSION_EVENT_UNMODELLED, event);
                } else if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::PipelineEvent>(batch, run, || self.reader_at(at), event);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_pipeline.consume", taken);
                    self.reader_source(self.reader_at(at), sites::EVENT_PIPELINE,
                        WhatIfOutcome::Selector { taken, route: "pipeline_statistics_event" }, Some(u64::from(event)), "-");
                    taken
                } {
                    self.note_skip(name::PIPELINE_STAT_EVENT_UNMODELLED);
                } else if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::StreamoutEvent>(batch, run, || self.reader_at(at), event);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_streamout.consume", taken);
                    self.reader_source(self.reader_at(at), sites::EVENT_STREAMOUT,
                        WhatIfOutcome::Selector { taken, route: "streamout_statistics_event" }, Some(u64::from(event)), "-");
                    taken
                } {
                    self.note_skip_detail(name::STREAMOUT_STAT_EVENT_UNMODELLED, event);
                } else {
                    named = {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at), packet_seal::OtherEvent::ROW, packet_seal::OtherEvent::FACTS,
                        );
                        let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.other_event.taken", false);
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.other_event.consume", result)
                    };
                }
                self.reader_source(self.reader_at(at), sites::EVENT_UNNAMED,
                    WhatIfOutcome::Selector { taken: !named, route: "other_event_type" }, Some(u64::from(event)), "-");
                // The packet's layout is defined only for the indices of PAL `ME_EVENT_WRITE_event_index_enum`: 0 (other) and 4
                // (cs_vs_ps_partial_flush) carry no address (ordinal3 and ordinal4 are defined for indices 1 to 3 only), so such an event
                // writes nothing to memory; the event type is a flush, sync, trace or counter control of the GPU itself, which a native
                // engine does with its own barriers. Any other index with a type that has no rule for it (5 to 7, 12 to 15, GFX11 8 to 11, or
                // 1 to 3 with a type that does not carry that form) is named. Cost: two compares per EVENT_WRITE.
                if !named {
                    if !{
                        let (mut evaluation, pass) =
                            evaluate::<P, packet_seal::EventIndex>(batch, run, || self.reader_at(at), (event, index));
                        let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_index.consume", pass);
                        self.reader_source(self.reader_at(at), sites::EVENT_INDEX,
                            WhatIfOutcome::Exact(pass), Some(u64::from(index)), name::EVENT_INDEX_UNMODELLED);
                        pass
                    } {
                        self.note_skip_detail(name::EVENT_INDEX_UNMODELLED, index);
                    }
                }
                // One rule for every event type that carries an address (`event_address_index`): with its index and fewer than 3
                // payload dwords the address words are missing; with a high dword past bit 47 the address is not one the engine reads.
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::EventAddress>(batch, run, || self.reader_at(at), (event, index));
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_address_form.consume", taken);
                    self.reader_source(self.reader_at(at), sites::EVENT_ADDRESS_FORM,
                        WhatIfOutcome::Selector { taken, route: "event_address_form" }, Some(u64::from(first)), "-");
                    taken
                } {
                    if !{
                        let (mut evaluation, pass) =
                            evaluate::<P, packet_seal::EventAddressSize>(batch, run, || self.reader_at(at), n);
                        let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_address_size.consume", pass);
                        self.reader_source(self.reader_at(at), sites::EVENT_ADDRESS_SIZE,
                            WhatIfOutcome::Exact(pass), Some(n), name::OCCLUSION_EVENT_NO_ADDRESS);
                        pass
                    } {
                        self.note_skip_detail(name::OCCLUSION_EVENT_NO_ADDRESS, event);
                    } else {
                        let high = p(2);
                        if !{
                            let (mut evaluation, pass) =
                                evaluate::<P, packet_seal::EventAddressHigh>(batch, run, || self.reader_at(at), high);
                            let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_address_high.consume", pass);
                            self.reader_source(self.reader_at(at), sites::EVENT_ADDRESS_HIGH,
                                WhatIfOutcome::Exact(pass), Some(u64::from(high)), name::EVENT_ADDRESS_HIGH_BITS);
                            pass
                        } {
                            self.note_skip_detail(name::EVENT_ADDRESS_HIGH_BITS, event);
                        }
                    }
                    // PAL `PM4_ME_EVENT_WRITE` ordinal3: reserved1 2:0 below address_lo 31:3. One AND per address-carrying event.
                    if n >= 3 {
                        let low = p(1);
                        if !{
                            let (mut evaluation, pass) =
                                evaluate::<P, packet_seal::EventAddressLow>(batch, run, || self.reader_at(at), low);
                            let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.event_address_low.consume", pass);
                            self.reader_source(self.reader_at(at), sites::EVENT_ADDRESS_LOW,
                                WhatIfOutcome::Exact(pass), Some(u64::from(low)), name::EVENT_WRITE_ADDRESS_RESERVED_BITS);
                            pass
                        } {
                            self.note_skip_detail(name::EVENT_WRITE_ADDRESS_RESERVED_BITS, event);
                        }
                    }
                }
            }
            op::INDEX_TYPE => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::IndexType>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.index_type.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "index_type", encodings: None }, Some(u64::from(opcode)), "-");
                self.regs.set(Space::Uc, REG_VGT_INDEX_TYPE, selected);
            }
            op::INDEX_BASE => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::IndexBase>(batch, run, || self.reader_at(at), addr64(p(0), p(1)));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.index_base.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "index_base", encodings: None }, Some(u64::from(opcode)), "-");
                self.index_base = selected
            }
            op::INDEX_BUFFER_SIZE => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::IndexBufferSize>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.index_buffer_size.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "index_buffer_size", encodings: None }, Some(u64::from(opcode)), "-");
                self.index_count = selected
            }
            op::NUM_INSTANCES => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::NumInstances>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.num_instances.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "num_instances", encodings: None }, Some(u64::from(opcode)), "-");
                self.num_instances = selected.max(1);
                self.num_instances_set = true;
            }
            op::SET_BASE => {
                // PAL `PM4_PFP_SET_BASE` (gfx9_plus_merged_f32_pfp_pm4_packets.h): base_index in bits 3:0 of the first word (0
                // display_list_patch_table_base, 1 patch_table_base, 4 load_reg_index_base, 5 indirect_data_base, 6
                // execute_indirect_v2), the address in bits 31:3 of the second word and the third (the low 3 bits are reserved),
                // and PAL's `BuildSetBase` sets one packet's base_index and shader type (bit 1 of the header: 0 graphics, 1
                // compute). PAL sets the base of an indirect draw and of an indirect dispatch with base_index 1, the shader type
                // telling which (`CmdDispatchIndirect`: ShaderGraphics or ShaderCompute).
                // This title's own command library (`hle/libs/agc_cmd.rs`, `sceAgcDcbSetBaseIndirectArgs`: "compute uses index 2
                // here") writes the indirect-dispatch base of the graphics ring as base_index 2 with the compute shader type, and
                // that is the only packet of base_index 2 it emits: the pair (2, compute) is the dispatch base as well. Any other
                // pair, or a reserved bit set, is a base this reader does not decode: both indirect bases are then unknown
                // (`bases_unknown`) until a SET_BASE that sets one, and a command that stands on one refuses.
                let compute = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetBase>(batch, run, || self.reader_at(at), h & 2 != 0);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_base.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_base", encodings: None }, Some(u64::from(opcode)), "-");
                if self.live.is_some() && p(0) & 0xf == 4 {
                    if p(0) == 4 && p(1) & 7 == 0 {
                        self.register_load_base[compute as usize] =
                            Some((addr64(p(1), p(2)), !self.regs.unproven_writes));
                    } else {
                        self.note_skip_detail(name::SET_BASE_UNKNOWN, 4 | (u32::from(compute) << 4));
                    }
                    return Flow::Next;
                }
                if {
                    let mut evaluation =
                        packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::DataBase::ROW, packet_seal::DataBase::FACTS);
                    let taken = data_base(&mut evaluation, p);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.base_data.consume", taken);
                    self.reader_source(self.reader_at(at), sites::BASE_DATA,
                        WhatIfOutcome::Selector { taken, route: "set_base_dma_data" }, Some(u64::from(taken)), "-");
                    taken
                } {
                    // base_index 5, `indirect_data_base`: the base of DMA_DATA's indirect addresses, one per shader type; neither indirect-draw base changes.
                    self.indirect_data_base[compute as usize] = DataBase::Set(addr64(p(1), p(2)));
                } else if {
                    let mut evaluation =
                        packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::ArgumentBase::ROW, packet_seal::ArgumentBase::FACTS);
                    let pass = argument_base(&mut evaluation, p, compute);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.base_args.consume", pass);
                    self.reader_source(self.reader_at(at), sites::BASE_ARGS,
                        WhatIfOutcome::Exact(pass), Some(u64::from(pass)), name::SET_BASE_UNKNOWN);
                    pass
                } {
                    let base = addr64(p(1), p(2));
                    if {
                        let (mut evaluation, taken) =
                            evaluate::<P, packet_seal::ComputeBase>(batch, run, || self.reader_at(at), compute);
                        let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.base_compute.consume", taken);
                        self.reader_source(self.reader_at(at), sites::BASE_COMPUTE,
                            WhatIfOutcome::Selector { taken, route: "set_base_compute" }, Some(u64::from(h)), "-");
                        taken
                    } {
                        self.dispatch_indirect_base = base;
                        self.bases_unknown &= !2;
                    } else {
                        self.draw_indirect_base = {
                            let mut evaluation = packet_seal::begin::<P>(
                                batch, run, || self.reader_at(at), packet_seal::GraphicsBase::ROW, packet_seal::GraphicsBase::FACTS,
                            );
                            let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.graphics_base.taken", base);
                            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.graphics_base.consume", result)
                        };
                        self.bases_unknown &= !1;
                        self.draw_argument_base = Some(DrawArgumentBase {
                            address: self.draw_indirect_base,
                            source: self.packet_occurrence(at, n),
                        });
                    }
                } else {
                    let unknown = {
                        let mut evaluation = packet_seal::begin::<P>(
                            batch, run, || self.reader_at(at), packet_seal::UnknownBases::ROW, packet_seal::UnknownBases::FACTS,
                        );
                        let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.unknown_bases.taken", 3);
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.unknown_bases.consume", result)
                    };
                    self.note_skip_detail(name::SET_BASE_UNKNOWN, p(0) & 0xF | (h >> 1 & 1) << 4);
                    self.bases_unknown = unknown;
                    self.draw_argument_base = None;
                }
            }
            op::SET_PREDICATION => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::SetPredication>(batch, run, || self.reader_at(at), n);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.set_predication.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "set_predication", encodings: None }, Some(u64::from(opcode)), "-");
                self.set_predication(selected, p)
            }
            op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT
            | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDEX_MULTI_AUTO => {
                let opcode = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::Draw>(batch, run, || self.reader_at(at), opcode);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.draw.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "draw", encodings: None }, Some(u64::from(opcode)), "-");
                self.draw(opcode, h);
                self.observe_owned(opcode, h, at, n, p);
                self.notify(opcode, h, at, n, p);
            }
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => {
                let opcode = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::Dispatch>(batch, run, || self.reader_at(at), opcode);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.dispatch.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "dispatch", encodings: None }, Some(u64::from(opcode)), "-");
                self.probe_cmd("dispatch", opcode, self.counts.dispatches + 1);
                self.dispatch(opcode, h, n, p);
                self.notify(opcode, h, at, n, p);
            }
            op::WRITE_DATA => {
                self.probe_cmd("cp write_data", opcode, self.counts.write_data + 1);
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::WriteData>(batch, run, || self.reader_at(at), n);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.write_data.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "write_data", encodings: None }, Some(u64::from(opcode)), "-");
                self.write_data(selected, p)
            }
            op::COPY_DATA => {
                self.probe_cmd("cp copy_data", opcode, self.counts.copy_data + 1);
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::CopyData>(batch, run, || self.reader_at(at), p);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.copy_data.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "copy_data", encodings: None }, Some(u64::from(opcode)), "-");
                self.copy_data(selected)
            }
            op::DMA_DATA => {
                self.probe_cmd("cp dma_data", opcode, self.counts.dma_data + 1);
                let c1 = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::DmaData>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.dma_data.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "dma_data", encodings: None }, Some(u64::from(opcode)), "-");
                let c6 = p(5);
                let source = {
                    let (mut evaluation, source) =
                        evaluate::<P, packet_seal::DmaSource>(batch, run, || self.reader_at(at), (c1, c6));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.dma_source.consume", source)
                };
                if <D::WhatIf as WhatIfPolicy>::ENABLED && let Some(hook) = &mut self.hook {
                    let command = At { queue: self.queue, submit: self.counts.submits, packet: at, seq: self.counts.packets };
                    hook.what_if_dma_form(command, c1, c6);
                }
                self.reader_source(self.reader_at(at), sites::DMA_SOURCE,
                    WhatIfOutcome::Exact(source.is_ok()), Some(u64::from(c1) << 32 | u64::from(c6)), DMA_DATA_SRC_SEL_SAS_UNMODELLED);
                match source {
                    Ok(()) => self.dma_data(p, h & 2 != 0),
                    Err(source) => {
                        self.counts.dma_data += 1;
                        self.note_skip_detail(DMA_DATA_SRC_SEL_SAS_UNMODELLED, source);
                    }
                }
            }
            op::RELEASE_MEM => {
                self.probe_cmd("cp release_mem", opcode, self.counts.release_mem + 1);
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::ReleaseMem>(batch, run, || self.reader_at(at), p);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.release_mem.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "release_mem", encodings: None }, Some(u64::from(opcode)), "-");
                self.release_mem(selected)
            }
            op::WAIT_REG_MEM => {
                let control = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::WaitRegMem>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.wait_reg_mem.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "wait_reg_mem", encodings: None }, Some(u64::from(opcode)), "-");
                let address = addr64(p(1), p(2));
                let wide = {
                    let mut evaluation = packet_seal::begin::<P>(
                        batch, run, || self.reader_at(at), packet_seal::WaitWord::ROW, packet_seal::WaitWord::FACTS,
                    );
                    let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.wait_word.taken", false);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.wait_word.consume", result)
                };
                return self.wait_reg_mem(control, address, wide, p(3) as u64, p(4) as u64);
            }
            op::WAIT_REG_MEM64 => {
                let control = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::WaitRegMem64>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.wait_reg_mem64.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "wait_reg_mem64", encodings: None }, Some(u64::from(opcode)), "-");
                let address = addr64(p(1), p(2));
                let wide = {
                    let mut evaluation = packet_seal::begin::<P>(
                        batch, run, || self.reader_at(at), packet_seal::WaitDoubleword::ROW, packet_seal::WaitDoubleword::FACTS,
                    );
                    let result = rdna::decide!(P, &mut evaluation, "translation.reader.packet.wait_doubleword.taken", true);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.wait_doubleword.consume", result)
                };
                return self.wait_reg_mem(control, address, wide, addr64(p(3), p(4)), addr64(p(5), p(6)));
            }
            op::COND_EXEC => {
                // The word at the address is zero: skip the next `skip` dwords.
                let address_low = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::CondExec>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.cond_exec.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "cond_exec", encodings: None }, Some(u64::from(opcode)), "-");
                let a = addr64(address_low, p(1));
                let skip = p(3) & 0x3FFF;
                let read_proof = if let Some(address) = {
                    let (mut evaluation, address) = self.cond_exec_mapped::<P>(batch, run, at, a);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_mapped_read.consume", address)
                } {
                    let mut evaluation = packet_seal::begin::<P>(
                        batch, run, || self.reader_at(at), packet_seal::CondVisible::ROW, packet_seal::CondVisible::FACTS,
                    );
                    let visible = self.before_cpu_read_with(&mut evaluation, address, 4);
                    Some(rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_visible.consume", visible))
                } else {
                    None
                };
                let (mut evaluation, read) =
                    evaluate::<P, packet_seal::CondRead>(batch, run, || self.reader_at(at), read_proof);
                match {
                    let adopted = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_read.consume", read);
                    drop(evaluation);
                    adopted
                } {
                    packet_seal::CondReadiness::Unmapped => {
                        self.note_skip(name::COND_EXEC_UNREADABLE);
                        self.what_if_reader(at, TranslationCheck::ReaderControl, WhatIfOutcome::Exact(false), Some(a), name::COND_EXEC_UNREADABLE);
                        self.what_if_reader(at, TranslationCheck::Site(sites::COND_WORD),
                            WhatIfOutcome::MaskEqual { mask: u32::MAX, expected: 0 }, None, "-");
                    }
                    read @ (packet_seal::CondReadiness::Unproved | packet_seal::CondReadiness::Readable) => {
                        let visible = matches!(read, packet_seal::CondReadiness::Readable);
                        self.what_if_reader(at, TranslationCheck::ReaderControl, WhatIfOutcome::Exact(visible), Some(a), "cond_exec_read_unproved");
                        self.reader_source(self.reader_at(at), sites::COND_VISIBLE, WhatIfOutcome::Exact(visible), Some(a), "cond_exec_read_unproved");
                        if let Some(stop) = {
                            let (mut evaluation, stop) =
                                evaluate::<P, packet_seal::CondProofStop>(batch, run, || self.reader_at(at), visible);
                            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_proof_stop.consume", stop)
                        } {
                            self.packet_assume_cond_read_proof(at, a);
                            return stop;
                        }
                        let word = self.host.rd32(a);
                        if {
                            let (mut evaluation, taken) =
                                evaluate::<P, packet_seal::CondWord>(batch, run, || self.reader_at(at), word);
                            let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_word.consume", taken);
                            self.reader_source(self.reader_at(at), sites::COND_WORD,
                                WhatIfOutcome::Selector { taken, route: "cond_exec_skip" }, Some(u64::from(word)), "-");
                            taken
                        } {
                            return {
                                let (mut evaluation, result) =
                                    evaluate::<P, packet_seal::CondSkipReturn>(batch, run, || self.reader_at(at), skip);
                                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.cond_skip_return.consume", result)
                            };
                        }
                    }
                }
            }
            op::INDIRECT_BUFFER => {
                let address_low = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::IndirectBuffer>(batch, run, || self.reader_at(at), p(0) & !3);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.indirect_buffer.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "indirect_buffer", encodings: None }, Some(u64::from(opcode)), "-");
                let a = addr64(address_low, p(1));
                let c = p(2);
                let size = c & 0xF_FFFF;
                // PAL `PM4_PFP_INDIRECT_BUFFER` ordinal4: ib_size 19:0, chain 20, pre_ena 21, vmid 27:24, cache_policy 29:28 (a cache hint, all
                // four values defined), pre_resume 30. pre_ena only enables a preemption the walk never does. A nonzero vmid is another address
                // space and pre_resume a buffer resumed after a preemption: neither is carried out, the buffer is named and not followed.
                if !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::IndirectVmid>(batch, run, || self.reader_at(at), c);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.ib_vmid.consume", pass);
                    self.reader_source(self.reader_at(at), sites::IB_VMID,
                        WhatIfOutcome::Exact(pass), Some(u64::from((c >> 24) & 0xF)), "indirect_buffer_vmid_unmodelled");
                    pass
                } {
                    let flow = {
                        let (mut evaluation, result) =
                            evaluate::<P, packet_seal::IndirectVmidReturn>(batch, run, || self.reader_at(at), ());
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.indirect_vmid_return.consume", result)
                    };
                    self.note_skip_detail(name::INDIRECT_BUFFER_FIELD_UNMODELLED, 1);
                    self.what_if_suffix(a, 4 * u64::from(size), "indirect_buffer_vmid_unmodelled");
                    return flow;
                }
                if !{
                    let (mut evaluation, pass) =
                        evaluate::<P, packet_seal::IndirectResume>(batch, run, || self.reader_at(at), c);
                    let pass = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.ib_resume.consume", pass);
                    self.reader_source(self.reader_at(at), sites::IB_RESUME,
                        WhatIfOutcome::Exact(pass), Some(u64::from(c)), "indirect_buffer_pre_resume_unmodelled");
                    pass
                } {
                    let flow = {
                        let (mut evaluation, result) =
                            evaluate::<P, packet_seal::IndirectResumeReturn>(batch, run, || self.reader_at(at), ());
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.indirect_resume_return.consume", result)
                    };
                    self.note_skip_detail(name::INDIRECT_BUFFER_FIELD_UNMODELLED, 2);
                    self.what_if_suffix(a, 4 * u64::from(size), "indirect_buffer_pre_resume_unmodelled");
                    return flow;
                }
                if {
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::IndirectChain>(batch, run, || self.reader_at(at), c);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.ib_chain.consume", taken);
                    self.reader_source(self.reader_at(at), sites::IB_CHAIN,
                        WhatIfOutcome::Selector { taken, route: "indirect_buffer_chain" }, Some(u64::from(c)), "-");
                    taken
                } {
                    return {
                        let (mut evaluation, result) =
                            evaluate::<P, packet_seal::IndirectChainReturn>(batch, run, || self.reader_at(at), (a, size));
                        rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.indirect_chain_return.consume", result)
                    };
                }
                P::flush(self, batch, run);
                self.nested(a, size, at);
            }
            op::REWIND => {
                // The parser stalls until the CPU marks the packet valid.
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::Rewind>(batch, run, || self.reader_at(at), p(0));
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.rewind.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "rewind", encodings: None }, Some(u64::from(opcode)), "-");
                if !{
                    let (mut evaluation, taken) =
                        evaluate::<P, packet_seal::RewindValid>(batch, run, || self.reader_at(at), selected);
                    let taken = rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.rewind_valid.consume", taken);
                    self.reader_source(self.reader_at(at), sites::REWIND_VALID,
                        WhatIfOutcome::Selector { taken, route: "rewind_already_valid" }, Some(u64::from(taken)), "-");
                    taken
                } {
                    let result = {
                        let mut evaluation =
                            packet_seal::begin::<P>(batch, run, || self.reader_at(at), packet_seal::RewindWait::ROW, packet_seal::RewindWait::FACTS);
                        let result = self.wait_rewind_valid(&mut evaluation, at);
                        Self::adopt_rewind_wait(&mut evaluation, result)
                    };
                    if let Some(valid) = result {
                        self.reader_source(self.reader_at(at), sites::REWIND_WAIT,
                            WhatIfOutcome::Exact(valid), Some(at + 4), name::STOP_REWIND_NEVER_VALID);
                    } else {
                        self.reader_source(self.reader_at(at), sites::REWIND_WAIT, WhatIfOutcome::Unresolved("rewind_wait_interrupted"), Some(at + 4), name::STOP_REWIND_NEVER_VALID);
                    }
                    self.reader_source(self.reader_at(at), sites::REWIND_TIMEOUT,
                        WhatIfOutcome::Selector { taken: result == Some(false), route: "rewind_wait_budget_exhausted" }, Some(0), "-");
                    self.reader_source(self.reader_at(at), sites::REWIND_STOP,
                        WhatIfOutcome::Selector { taken: result.is_none(), route: "rewind_wait_interrupted" }, Some(0), "-");
                    match result {
                        Some(true) => {}
                        Some(false) => {
                            let flow = {
                                let (mut evaluation, result) =
                                    evaluate::<P, packet_seal::RewindTimeoutReturn>(batch, run, || self.reader_at(at), ());
                                rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.rewind_timeout_return.consume", result)
                            };
                            self.stop(name::STOP_REWIND_NEVER_VALID, at);
                            return flow;
                        }
                        None => return {
                            let (mut evaluation, result) =
                                evaluate::<P, packet_seal::RewindInterruptedReturn>(batch, run, || self.reader_at(at), ());
                            rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.rewind_interrupted_return.consume", result)
                        },
                    }
                }
            }
            _ => {
                let selected = {
                    let (mut evaluation, result) =
                        evaluate::<P, packet_opcode::Unmodelled>(batch, run, || self.reader_at(at), opcode);
                    rdna::consume_decision!(P, &mut evaluation, "translation.reader.packet.opcode.unmodelled.consume", result)
                }.0;
                self.reader_source(self.reader_at(at), sites::PACKET_OPCODE, WhatIfOutcome::Disposition { route: "unmodelled", encodings: None }, Some(u64::from(opcode)), "-");
                self.note_skip_detail(name::UNKNOWN_OP_PREFIX, selected)
            }
        }
        Flow::Next
    }

    /// SET_PREDICATION: the whole packet is kept, so a later route (conditional rendering) needs no new decode. PAL
    /// `PM4_PFP_SET_PREDICATION` (`gfx9_plus_merged_f32_pfp_pm4_packets.h`), ordinal2: `reserved1 : 8`, `pred_bool : 1` (bit 8; 0
    /// `draw_if_not_visible_or_overflow`, 1 `draw_if_visible_or_no_overflow`), `reserved2 : 3`, `hint : 1` (bit 12; 0
    /// `wait_until_final_zpass_written`, 1 `draw_if_not_final_zpass_written`), `reserved3 : 3`, `pred_op : 3` (bits 18:16), `reserved4 : 12`,
    /// `continue_bit : 1` (bit 31; 0 `new_set_predication`, 1 `continue_set_predication`); ordinal3: `reserved1 : 4`, `start_addr_lo : 28`
    /// (so a 16-byte-aligned address), ordinal4: `start_addr_hi`, 4 dwords with the header. `pred_op`: 0 `clear_predicate`, 1
    /// `set_zpass_predicate`, 2 `set_primcount_predicate`, 3 `DX12`, 4 `Vulkan`; Mesa `sid.h` names them `PREDICATION_OP_CLEAR`, `_ZPASS`,
    /// `_PRIMCOUNT`, `PREDICATION_OP_BOOL64 V_201_DX12` and `PREDICATION_OP_BOOL32 V_201_VULKAN`: 3 is a 64-bit value in memory and 4 a
    /// 32-bit one. The title's own command library (`sceAgcDcbSetPredication`, the module the game ships) writes exactly these four dwords;
    /// a fourth payload dword, which neither PAL's packet nor that library has (saves taken from an earlier port writer carry one), is kept as `count`. A value with no
    /// rule (an operation of 5 to 7, a control bit outside the four fields, an address with its low four bits set, an address missing or
    /// with a high dword past bit 47) is named `predication_field_unmodelled` with the field (the packet's state is still kept as
    /// written). A draw or dispatch under it still refuses as `draw_predicated`.
    fn set_predication(&mut self, n: u64, p: &dyn Fn(u64) -> u32) {
        let ctl = p(0);
        let pop = (ctl >> 16) & 7;
        const FIELDS: u32 = 7 << 16 | 1 << 12 | 1 << 8 | 1 << 31;
        if ctl & !FIELDS != 0 {
            self.note_skip_detail(name::PREDICATION_FIELD_UNMODELLED, PRED_FIELD_CONTROL_BITS);
        }
        if pop > 4 {
            self.note_skip_detail(name::PREDICATION_FIELD_UNMODELLED, PRED_FIELD_OPERATION);
        }
        if pop == 0 {
            self.pred = None;
            return;
        }
        if n < 3 {
            self.note_skip_detail(name::PREDICATION_FIELD_UNMODELLED, PRED_FIELD_NO_ADDRESS);
        } else {
            if p(1) & 0xF != 0 {
                self.note_skip_detail(name::PREDICATION_FIELD_UNMODELLED, PRED_FIELD_ADDRESS_ALIGNMENT);
            }
            if address_beyond_48_bits(p(2)) {
                self.note_skip_detail(name::PREDICATION_FIELD_UNMODELLED, PRED_FIELD_ADDRESS_HIGH_BITS);
            }
        }
        self.pred = Some(Pred {
            op: pop,
            cond: (ctl >> 8) & 1,
            hint: (ctl >> 12) & 1,
            cont: ctl >> 31,
            addr: if n >= 3 { addr64(p(1), p(2)) } else { 0 },
            count: if n >= 4 { p(3) } else { 0 },
            has_count: n >= 4,
        });
    }

    /// A draw packet: counted by form. The indirect forms' argument records are not read (the GPU
    /// writes them, and no GPU work runs).
    ///
    /// The draw count rule is the old core's `NPASS WINDOW decoded_draws` (`cp::DRAWS`, cp.rs:11006 and
    /// :12765): ONE per draw packet, whatever its form. A multi-draw packet (DRAW_INDIRECT_MULTI,
    /// DRAW_INDEX_INDIRECT_MULTI) is one decoded draw, not its expansion: the expansion
    /// (`cp::MDI_DRAWS`, a separate figure of the old `gpu totals` line) needs the argument records and
    /// the count word, which only GPU work writes, so no proven number of it exists here. The private
    /// multi-instanced draw counts one too. Dispatches likewise (`cp::DISPATCHES`).
    fn draw(&mut self, opcode: u32, h: u32) {
        self.note_unrun_writer();
        let c = &mut self.counts;
        c.draws += 1;
        match opcode {
            op::DRAW_INDEX_2 => c.draw_index_2 += 1,
            op::DRAW_INDEX_AUTO => c.draw_index_auto += 1,
            op::DRAW_INDEX_OFFSET_2 => c.draw_index_offset_2 += 1,
            op::DRAW_INDEX_MULTI_AUTO => c.draw_multi_auto += 1,
            op::DRAW_INDIRECT => {
                c.draw_indirect += 1;
                c.indirect_draws += 1;
            }
            op::DRAW_INDEX_INDIRECT => {
                c.draw_index_indirect += 1;
                c.indirect_draws += 1;
            }
            op::DRAW_INDIRECT_MULTI => {
                c.draw_indirect_multi += 1;
                c.indirect_draws += 1;
            }
            op::DRAW_INDEX_INDIRECT_MULTI => {
                c.draw_index_indirect_multi += 1;
                c.indirect_draws += 1;
            }
            _ => {}
        }
        if h & 1 != 0 && self.pred.is_some() {
            self.note_skip(name::PREDICATION_NOT_APPLIED);
        }
    }

    /// Whether a draw or dispatch consumer is installed (the hook, or a dispatch sink). Its guest reads (descriptors,
    /// user data, image and sampler words, indirect records, index and vertex setup) go through the arena, the old
    /// core's stage prepare or raw memory, not through `Host`, so `before_cpu_read` does not see them. A reader that has
    /// one holds every ordered cross-queue wait until the writer's batch has published (`Spine::wait_mem_for`).
    pub(super) fn consumers_read_unguarded(&self) -> bool {
        // (A live engine's consumers read through its arena, which refuses a word a pending GPU write has not published and
        // answers an unpublished CP word from its overlay: that is their guard.)
        self.live.is_none() && (self.hook.is_some() || self.cs.as_ref().is_some_and(|c| c.sink.is_some()))
    }

    /// A draw inside a direct walk's claimed packets is checked against that walk's own draws (`ownership`). Evidence only:
    /// the draw still goes to the hook. One `Option` test when no ledger is installed. At its entry into a claim the reader
    /// gives the queue it owns the packets on: its queue and, attached to the native timeline, its slot and the newest batch
    /// recorded there (this draw is not recorded yet: `notify` follows), and, attached to a live engine (`attach_order`), that
    /// queue's native ordering: its arena and the spine of that slot.
    fn observe_owned(&mut self, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32) {
        let Some(ledger) = self.owned else { return };
        let visit = ownership::Visit {
            at,
            opcode,
            offset: (n >= 1).then(|| p(0)),
            base: self.draw_indirect_base,
            predicated: h & 1 != 0 && self.pred.is_some(),
        };
        let (queue, spine, arena) = (self.queue, &self.spine, &self.order_arena);
        let point = || ownership::QueuePoint {
            queue,
            timeline: spine.as_ref().map(|(s, slot)| (*slot, s.recorded_through(*slot))),
        };
        let order = || match (arena, spine) {
            (Some(arena), Some((s, slot))) => Some(ownership::OrderAt { arena: arena.clone(), spine: s.clone(), slot: *slot }),
            _ => None,
        };
        // Bit 0 of `bases_unknown`: an undecoded SET_BASE may have changed the draw base since the last one this reader decoded.
        let base_known = self.bases_unknown & 1 == 0;
        self.owned_tracker.draw_known(ledger, &*self.host, visit, base_known, &point, &order);
    }

    /// Hands a draw or dispatch to the hook (one `Option` test when there is none).
    fn notify(&mut self, opcode: u32, h: u32, at: u64, n: u64, p: &dyn Fn(u64) -> u32) {
        if self.hook.is_none() {
            return;
        }
        let mut words = [0; 16];
        let len = n.min(words.len() as u64) as usize;
        let payload = &mut words[..len];
        for (index, word) in payload.iter_mut().enumerate() {
            *word = p(index as u64);
        }
        self.notify_with(opcode, h, at, payload, self.num_instances, self.num_instances_set, None);
    }

    fn packet_occurrence(&self, at: u64, payload: u64) -> PacketOccurrence {
        PacketOccurrence {
            at: self.reader_at(at),
            buffer: self.command_buffer,
            bytes: GuestRange { base: at, len: 4 * (payload + 1) },
        }
    }

    fn record_graphics_writes(&mut self, at: u64, n: u64, mut writes: u8) {
        let Some(hook) = self.hook.as_ref().filter(|hook| hook.tracks_graphics_registrations()) else {
            self.graphics = None;
            return;
        };
        let setter = self.packet_occurrence(at, n);
        let graphics = self.graphics.get_or_insert([None; regdisp::GRAPHICS_PROGRAM_LO.len()]);
        while writes != 0 {
            let index = writes.trailing_zeros() as usize;
            writes &= writes - 1;
            graphics[index] = graphics_program_words(&self.regs, index).map(|words| {
                let program = (u64::from(words[0]) | u64::from(words[1] & 0xff) << 32) << 8;
                let registration = if program == 0 {
                    None
                } else {
                    hook.graphics_registration(program).map(|number| ShaderRegistration { address: program, number })
                };
                GraphicsSelection { setter, program, registration, words }
            });
        }
    }

    /// `notify` with the payload, instance count (and whether NUM_INSTANCES was set: `CommandCtx::num_instances_set`) and ids table the caller names (the private multi-instanced draw hands its fields over
    /// as a DRAW_INDEX_2 with the packet's own instance count; every other command holds the walk's NUM_INSTANCES).
    fn notify_with(&mut self, opcode: u32, h: u32, at: u64, payload: &[u32], num_instances: u32, num_instances_set: bool, instance_ids: Option<u64>) {
        let Some(mut hook) = self.hook.take() else { return };
        let context = CommandCtx {
            queue: self.queue,
            submit: self.counts.submits,
            seq: self.counts.packets,
            opcode,
            at,
            payload,
            regs: &self.regs,
            index_base: self.index_base,
            index_count: self.index_count,
            draw_indirect_base: self.draw_indirect_base,
            dispatch_indirect_base: self.dispatch_indirect_base,
            bases_unknown: self.bases_unknown,
            num_instances,
            num_instances_set,
            predicated: h & 1 != 0 && self.pred.is_some(),
            instance_ids,
        };
        if matches!(opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            hook.command(&context);
        } else {
            let draw = DrawInput {
                context: &context,
                occurrence: self.packet_occurrence(at, u64::from((h >> 16) & 0x3fff) + 1),
                graphics: self.graphics.as_ref(),
            };
            if matches!(opcode, op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI) {
                hook.indirect_draw(IndirectDrawInput { draw, base: self.draw_argument_base.as_ref() });
            } else {
                hook.draw_issue(draw);
            }
        }
        self.hook = Some(hook);
    }

    /// The private DRAW_INDEX_MULTI_INSTANCED packet (`sceAgcDcbDrawIndexMultiInstanced`: count, index address low and high, ids address
    /// low and high, instances, draw initiator): one indexed draw of `count` indices from the index address, `instances` times
    /// (Vulkan `vkCmdDrawIndexed`: `indexCount`, `instanceCount`), handed to the consumer that draws DRAW_INDEX_2 as a DRAW_INDEX_2
    /// whose payload is the library's own DrawIndex packet for the same arguments (`max_size` as DrawIndex writes it, the index address,
    /// `count`, the initiator) and whose instance count is the packet's. `instances` 0 is a draw of no instance: counted, nothing to hand
    /// over. The ids table travels beside it (`CommandCtx::instance_ids`). The fields are the writer's own (`agc_cmd::multi_instanced`);
    /// a packet of another argument count has no defined field: named.
    /// Cost: one hook call per packet, a 5-word payload; nothing when no hook is installed.
    fn draw_multi_instanced(&mut self, h: u32, at: u64, n: u64, a: &dyn Fn(u64) -> u32) {
        self.note_unrun_writer();
        self.counts.draws += 1;
        self.counts.draw_multi_instanced += 1;
        if h & 1 != 0 && self.pred.is_some() {
            self.note_skip(name::PREDICATION_NOT_APPLIED);
        }
        let draw = match crate::hle::libs::agc_cmd::multi_instanced::MultiInstanced::read(n, a) {
            Ok(draw) => draw,
            Err(n) => {
                let detail = n.min(u64::from(u32::MAX - 1)) as u32;
                self.skips.note_detail(name::DRAW_MULTI_INSTANCED_LAYOUT, detail);
                if D::ENABLED {
                    self.replay_reader_skip(at, pop::DRAW_INDEX_MULTI_INSTANCED, Some((name::DRAW_MULTI_INSTANCED_LAYOUT, detail)));
                }
                return;
            }
        };
        if draw.instances == 0 {
            if D::ENABLED {
                self.replay_reader_skip(at, pop::DRAW_INDEX_MULTI_INSTANCED, None);
            }
            return;
        }
        let payload = draw.draw_index_2();
        // (The packet carries its own instance count: the queue's NUM_INSTANCES is not read, so its being unset refuses nothing here.)
        self.notify_with(op::DRAW_INDEX_2, h, at, &payload, draw.instances, true, Some(draw.ids));
    }

    fn replay_reader_skip(&mut self, packet: u64, opcode: u32, reason: Option<(&'static str, u32)>) {
        let has_hook = self.sealed_guard(packet, ReaderGuard::SkipHook(self.hook.is_some()));
        if self.reader_selector(packet, sites::READER_SKIP_HOOK, has_hook, u64::from(opcode), "emit_reader_only_skip") {
            let reason = self.sealed_reader_reason(packet, reason);
            let native_accepts = reason.is_none();
            let reason_name = reason.map_or("reader_only_draw", |(name, _)| name);
            self.reader_rule_predicate(packet, TranslationCheck::ReaderSkip, native_accepts, u64::from(opcode), reason_name);
            self.what_if_reader(packet, TranslationCheck::ReaderSkip,
                WhatIfOutcome::Assumed { pass: native_accepts, proof: "reader_only_disposition_reached" },
                Some(u64::from(opcode)), reason_name);
            let at = self.reader_at(packet);
            self.hook.as_mut().unwrap().replay_reader_draw(at, opcode, reason);
        }
    }

    fn dispatch(&mut self, opcode: u32, h: u32, n: u64, p: &dyn Fn(u64) -> u32) {
        // A live engine runs the dispatches its consumer records: only one it did not run keeps `complete_writes` back.
        if self.live.is_none() {
            self.note_unrun_writer();
        }
        self.counts.dispatches += 1;
        if opcode == op::DISPATCH_INDIRECT {
            self.counts.indirect_dispatches += 1;
        }
        let predicated = h & 1 != 0 && self.pred.is_some();
        if predicated {
            self.note_skip(name::PREDICATION_NOT_APPLIED);
        }
        let verdict = if self.cs.is_some() { self.cs_dispatch(opcode, predicated, n, p) } else { None };
        if self.live.is_some() && verdict != Some(Verdict::Done) {
            self.note_unrun_writer();
        }
    }

    /// The compute accounting of one dispatch: its program (by the registered content hash), direct or
    /// indirect, and the consumer if one is installed. The indirect arguments are not read here (the GPU
    /// writes them): the packet names their range.
    fn cs_dispatch(&mut self, opcode: u32, predicated: bool, n: u64, p: &dyn Fn(u64) -> u32) -> Option<Verdict> {
        let indirect = opcode == op::DISPATCH_INDIRECT;
        use super::issue::allwhy::what_if::Policy as _;
        use rdna::seal::{Evaluation, Input, Occurrence, Provenance, Run};

        let at = At { queue: self.queue, submit: self.counts.submits, packet: self.cur_packet, seq: self.counts.packets };
        let mut evaluation = D::WhatIf::cp_evaluation(&mut self.cp_seal, |capture| Input {
            row: DISPATCH_PACKET,
            scenario: "cp-replay",
            class: "command_operands",
            occurrence: Occurrence { command: at.cmd(), version: at.packet, generation: at.submit },
            run: Run::Replay { capture },
            provenance: Provenance::Exact { facts: "executed PM4 packet and the reader's SET_BASE state" },
            device_offer: 0,
            specialization: "dispatch packet operands",
        });
        let packet = if let Some(evaluation) = &mut evaluation {
            decide_dispatch_packet(evaluation, indirect, predicated, n, p, self.bases_unknown, self.dispatch_indirect_base)
        } else {
            decide_dispatch_packet(&mut Evaluation::off(), indirect, predicated, n, p, self.bases_unknown, self.dispatch_indirect_base)
        };
        // A NUM_THREAD_PARTIAL that makes no partial group is the whole-group dispatch (`compute::whole_launch`: the sources and the cases);
        // the hook and the consumer both see that launch.
        let (packet, regs) = match super::compute::whole_launch(&packet, &self.regs) {
            Some((packet, canonical)) => (packet, std::borrow::Cow::Owned(canonical)),
            None => (packet, std::borrow::Cow::Borrowed(&self.regs)),
        };
        if D::ENABLED {
            if let Some(hook) = self.hook.as_mut() {
                hook.replay_dispatch_packet(at, opcode, &regs, &packet);
            }
        }
        // The compute registers the dispatch applies must have been written (`regvalid`): else the dispatch is refused by the register's name.
        let cs = self.cs.as_mut()?;
        if let Err(why) = super::regs::regvalid::dispatch(&self.regs) {
            return cs.register_refused(&at, &self.regs, indirect, why);
        }
        let packet = if let Some(evaluation) = &mut evaluation {
            consume_dispatch_packet(evaluation, packet)
        } else {
            consume_dispatch_packet(&mut Evaluation::off(), packet)
        };
        cs.dispatch(&*self.host, &at, packet, super::compute::program_address(&self.regs), &regs, indirect)
    }

    /// Lane S: a draw or dispatch was decoded and not run (nothing runs yet): `complete_writes` stays below this submission.
    #[inline]
    fn note_unrun_writer(&self) {
        if let Some((s, slot)) = &self.spine {
            s.note_unrun_writer(*slot, self.counts.submits);
        }
    }

    /// `DS_HEAP_PROBE`: the command whose GPU writes follow (one relaxed flag read when the probe is off).
    #[inline]
    fn probe_cmd(&self, what: &'static str, opcode: u32, number: u64) {
        if crate::heapprobe::on() {
            crate::heapprobe::set_cmd(crate::heapprobe::Cmd { what, queue: self.queue, submit: self.counts.submits, seq: self.counts.packets, opcode, packet: self.cur_packet, number, program: 0 });
        }
    }

    fn set_range(&mut self, space: Space, first: u32, n: u64, p: &dyn Fn(u64) -> u32) -> bool {
        if !self.regs.set_run(space, first, n, p) {
            self.note_skip_detail(name::REG_BEYOND_FILE, 1);
            return false;
        }
        if space == Space::Sh && crate::heapprobe::on() {
            crate::heapprobe::note_sh(first, n.saturating_sub(1) as u32, self.cur_packet);
        }
        true
    }

    #[inline(always)]
    fn set_instance_range<P: EvaluationPolicy>(
        &mut self, evaluation: &mut Evaluation<'_, P>, first: u32, n: u64, p: &dyn Fn(u64) -> u32,
    ) -> bool {
        if self.set_range(Space::Uc, first, n, p) && n >= 2 {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_uc_instances.yes", true)
        } else {
            rdna::decide!(P, evaluation, "translation.reader.packet.packet_uc_instances.no", false)
        }
    }

    fn set_live_indexed_sh(&mut self, opcode: u32, control: u32, payload: u64, p: &dyn Fn(u64) -> u32) {
        let index = control >> 28;
        let vmid_shift = (control >> 23) & 31;
        let insert_vmid = self.compute && index == 1;
        let cu_mask = opcode == op::SET_SH_REG_INDEX && index == 3;
        if control & 0x007f_0000 != 0 || vmid_shift != 0 && !insert_vmid
            || index != 0 && !insert_vmid && !cu_mask
        {
            self.note_skip_detail(name::REG_INDEX_UNMODELLED, control >> 16);
            return;
        }
        // Vulkan owns the address-space selection and eligible execution units.
        // Keep the supplied SH words for native shader and pipeline selection.
        // The PC does not supply the console's firmware-inserted bits.
        let predicated = self.regs.unproven_writes;
        self.regs.unproven_writes |= insert_vmid || cu_mask;
        if self.set_range(Space::Sh, control & 0xffff, payload, p) && (insert_vmid || cu_mask) {
            let reason = if insert_vmid { "set_sh_vmid_unproven" } else { "set_sh_cu_mask_unproven" };
            self.skips.note_count(reason, payload.saturating_sub(1));
        }
        self.regs.unproven_writes = predicated;
    }

    fn carry_sh_offset(&mut self, payload: u64, p: &dyn Fn(u64) -> u32) {
        if payload != 3 {
            self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
            return;
        }
        let control = p(0);
        let index = control >> 30;
        if control & 0x3fff_0000 != 0 || index == 3 {
            self.note_skip_detail(name::REG_INDEX_UNMODELLED, control >> 16);
            return;
        }
        let first = control & 0xffff;
        if self.regs.run_fits(Space::Sh, first, 1) {
            // PAL declares the union fields and mode names. It does not
            // establish a source base, offset unit or result value for these modes.
            self.regs.unprove_range(Space::Sh, first, 1);
            self.note_skip_detail(name::SET_SH_REG_OFFSET, index);
        } else {
            self.note_skip_detail(name::REG_BEYOND_FILE, 1);
        }
    }

    fn live_context_control(&mut self, load: u32, shadow: u32) {
        const REG_ENABLES: u32 = 1 | 1 << 1 | 1 << 15 | 1 << 16 | 1 << 24;
        const UPDATE: u32 = 1 << 31;
        const CE_RAM: u32 = 1 << 28;
        if (load & !(REG_ENABLES | UPDATE | CE_RAM)) | (shadow & !(REG_ENABLES | UPDATE)) != 0 {
            self.note_skip(name::CONTEXT_CONTROL_BITS_UNMODELLED);
        } else if load & (UPDATE | CE_RAM) == (UPDATE | CE_RAM) {
            self.note_skip("context_control_ce_ram_unmodelled");
        }
        // The enable words have no source address. PAL restores actual shadow
        // memory via the following LOAD packets. Native queues keep independent
        // register state across Vulkan submissions and need no firmware save.
    }

    fn load_packet(&mut self, space: Space, header: u32, payload: u64, p: &dyn Fn(u64) -> u32) {
        let live = self.live.is_some();
        if live && payload != 3 {
            if space == Space::Uc {
                self.load_live_register_ranges(space, payload, p);
            } else {
                self.load_live_register_index(space, header, payload, p);
            }
            return;
        }
        if payload == 4 && self.try_load_register_run(space, p) {
            return;
        }
        let at = self.cur_packet;
        let layout = self.sealed_guard(at, ReaderGuard::LoadLayout(payload));
        let layout = self.reader_check(at, sites::LOAD_SIZE, layout, payload, name::LOAD_PACKET_LAYOUT_UNMODELLED);
        if !layout {
            self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
            // Which registers a load of another layout writes is not known.
            if !live {
                self.regs.unprove(space);
            }
            return;
        }
        let index = p(0) & 3;
        let direct = self.sealed_guard(at, ReaderGuard::LoadIndex(index));
        let direct = self.reader_check(at, sites::LOAD_FLAGS, direct, u64::from(index), name::LOAD_PACKET_INDEX_UNMODELLED);
        if !direct {
            self.note_skip_detail(name::LOAD_PACKET_INDEX_UNMODELLED, p(0) & 3);
            if !live {
                self.regs.unprove(space);
            }
            return;
        }
        self.load_pairs(space, addr64(p(0), p(1)), p(2));
    }

    /// PAL's non-indexed packets concatenate a list of (register offset, count)
    /// ranges in the packet and their dwords in memory.
    fn load_live_register_ranges(&mut self, space: Space, payload: u64, p: &dyn Fn(u64) -> u32) {
        if payload < 4 || payload % 2 != 0 {
            self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
            return;
        }
        let (low, high) = (p(0), p(1));
        if low & 3 != 0 || high >> 16 != 0 || self.compute && space != Space::Sh {
            self.note_skip_detail(name::LOAD_PACKET_INDEX_UNMODELLED, low & 3);
            return;
        }
        let mut address = addr64(low, high);
        for field in (2..payload).step_by(2) {
            let (first, count) = (p(field), p(field + 1));
            if first >> 16 != 0 || count >> 14 != 0 {
                self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
                return;
            }
            self.load_live_register_run(space, first, count, Some((address, true)));
            if self.abandon {
                return;
            }
            // At most 8191 ranges of at most 16383 dwords from a 48-bit base.
            address += 4 * u64::from(count);
        }
    }

    /// PAL's four-word indexed forms separate the address mode from the data layout.
    fn load_live_register_index(&mut self, space: Space, header: u32, payload: u64, p: &dyn Fn(u64) -> u32) {
        if payload != 4 {
            self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
            return;
        }
        let (low, high, format, count) = (p(0), p(1), p(2), p(3));
        let mode = low & 3;
        if (mode >= 2 && space != Space::Sh) || mode == 3
            || self.compute && (space != Space::Sh || mode == 1)
        {
            self.note_skip_detail(name::LOAD_PACKET_INDEX_UNMODELLED, mode);
            return;
        }
        if format & 0x7fff_0000 != 0 || count >> 14 != 0 {
            self.note_skip_detail(name::LOAD_PACKET_LAYOUT_UNMODELLED, payload as u32);
            return;
        }
        if count == 0 {
            return;
        }
        let source = match mode {
            0 => Some((addr64(low, high & 0xffff), true)),
            1 if low == 1 && high & 3 == 0 => {
                let base = self.register_load_base[((header >> 1) & 1) as usize];
                let source = base.and_then(|(base, proven)| {
                    base.checked_add(u64::from(high)).map(|address| (address, proven))
                });
                if source.is_none() {
                    let reason = if base.is_none() { "load_register_base_unset" } else { "load_register_base_overflow" };
                    self.note_skip(reason);
                }
                source
            }
            1 => {
                self.note_skip_detail(name::LOAD_PACKET_INDEX_UNMODELLED, mode);
                return;
            }
            2 => self.live_register_load_pointer(addr64(low & !3, high & 0xffff)),
            _ => unreachable!("validated load index"),
        };
        if self.abandon {
            return;
        }
        if format >> 31 == 0 {
            self.load_live_register_run(space, format & 0xffff, count, source);
        } else {
            match source {
                Some((address, true)) => self.load_pairs(space, address, count),
                Some((address, false)) => {
                    let bytes = 8 * u64::from(count);
                    if self.register_load_ordered(address, bytes, "load_pairs_wait_unproven").is_some() {
                        let mapped = address.checked_add(bytes).is_some() && self.host.mapped(address, bytes);
                        self.carry_load_pairs(space, address, count, mapped, false);
                    }
                }
                // With no table address there are no destination offsets to carry.
                None => self.skips.note_count(name::LOAD_PAIRS_UNREADABLE, u64::from(count)),
            }
        }
    }

    fn live_register_load_pointer(&mut self, address: u64) -> Option<(u64, bool)> {
        if !self.host.mapped(address, 8) {
            self.note_skip("load_register_pointer_unreadable");
            return None;
        }
        let ordered = self.register_load_ordered(address, 8, "load_register_wait_unproven")?;
        let proven = ordered && self.host.check_read(address, 8, name::CPU_READ_SHADER_WRITTEN);
        if !proven {
            self.note_skip("load_register_pointer_unproven");
        }
        let pointer = addr64(self.cpu_rd32(address), self.cpu_rd32(address + 4));
        if pointer & 3 != 0 {
            self.note_skip("load_register_pointer_unaligned");
            return None;
        }
        Some((pointer, proven))
    }

    fn register_load_ordered(&mut self, address: u64, bytes: u64, wait_reason: &'static str) -> Option<bool> {
        let order = self.spine.as_ref().map_or(Ok(()), |(spine, slot)| spine.before_cpu_read(*slot, address, bytes));
        self.register_load_order_result(order, wait_reason)
    }

    fn load_live_register_run(&mut self, space: Space, first: u32, count: u32, source: Option<(u64, bool)>) {
        if count == 0 {
            return;
        }
        let dwords = u64::from(count);
        if !self.regs.run_fits(space, first, dwords) {
            self.note_skip_detail(name::REG_BEYOND_FILE, 1);
            return;
        }
        let Some((address, source_proven)) = source else {
            self.regs.unprove_range(space, first, count);
            self.skips.note_count(REGISTER_LOAD_UNREADABLE, dwords);
            return;
        };
        let bytes = 4 * dwords;
        if address.checked_add(bytes).is_none() {
            self.carry_register_run(space, first, count, address, false, false);
            return;
        }
        let mapped = self.host.mapped(address, bytes);
        let Some(ordered) = self.register_load_ordered(address, bytes, "load_register_wait_unproven") else {
            return;
        };
        let visible = ordered && source_proven;
        if mapped && visible && self.host.check_read(address, bytes, name::CPU_READ_SHADER_WRITTEN) {
            self.apply_register_run(space, address, first, count);
        } else {
            self.carry_register_run(space, first, count, address, mapped, visible);
        }
    }

    #[cold]
    fn carry_register_run(&mut self, space: Space, first: u32, count: u32, base: u64, mapped: bool, visible: bool) {
        let predicated = self.regs.unproven_writes;
        let mut unproven = 0;
        let mut unreadable = 0;
        for i in 0..count {
            let index = first + i;
            let Some(word) = base.checked_add(4 * (u64::from(i) + 1)).map(|end| end - 4) else {
                self.regs.unprove_range(space, index, count - i);
                unreadable += u64::from(count - i);
                break;
            };
            if !mapped && !self.host.mapped(word, 4) {
                self.regs.unprove_range(space, index, 1);
                unreadable += 1;
                continue;
            }
            let proven = visible && self.host.check_read(word, 4, name::CPU_READ_SHADER_WRITTEN);
            unproven += u64::from(!proven);
            self.regs.unproven_writes = predicated || !proven;
            let value = self.cpu_rd32(word);
            self.regs.set(space, index, value);
        }
        self.regs.unproven_writes = predicated;
        self.skips.note_count(REGISTER_LOAD_UNPROVEN, unproven);
        self.skips.note_count(REGISTER_LOAD_UNREADABLE, unreadable);
    }

    /// PAL's PFP LOAD_CONTEXT_REG_INDEX, LOAD_SH_REG_INDEX and LOAD_UCONFIG_REG:
    /// direct address (low two bits zero), ordinal4's 16-bit register offset and
    /// ordinal5's 14-bit count. An indexed load's data_format bit is zero for
    /// offset_and_size. LOAD_SH_REG_INDEX has the same direct form in GFX103+ MEC.
    #[cold]
    fn try_load_register_run(&mut self, space: Space, p: &dyn Fn(u64) -> u32) -> bool {
        let (low, high, first, count) = (p(0), p(1), p(2), p(3));
        if low & 3 != 0 || first >> 16 != 0 || count == 0 || count >> 14 != 0
            || self.compute && space != Space::Sh
        {
            return false;
        }

        let address = addr64(low, high);
        let dwords = u64::from(count);
        let bytes = 4 * dwords;
        if !self.regs.run_fits(space, first, dwords) {
            self.note_skip_detail(name::REG_BEYOND_FILE, 1);
            return true;
        }
        if address.checked_add(bytes).is_none()
            || !self.host.mapped(address, bytes)
            || !self.before_cpu_read(address, bytes)
        {
            self.regs.unprove_range(space, first, count);
            self.note_skip("load_register_run_unreadable");
            return true;
        }

        self.apply_register_run(space, address, first, count);
        true
    }

    fn apply_register_run(&mut self, space: Space, address: u64, first: u32, count: u32) {
        let dwords = u64::from(count);
        let bytes = 4 * dwords;
        let host = &self.host;
        let pages = self.cpu_pages.as_deref().filter(|pages| pages.touches(address, bytes));
        let (queue, submit) = (self.queue, self.counts.submits);
        let view = if pages.is_none() { host.view(address, dwords) } else { None };
        let read = |i| {
            let index = i - 1;
            if let Some(words) = view {
                return words.get(index as usize);
            }
            let word = address + 4 * index;
            pages
                .and_then(|p| p.word(queue, submit, word))
                .unwrap_or_else(|| host.rd32(word))
        };
        let written = self.regs.set_run(space, first, dwords + 1, &read);
        debug_assert!(written, "the register run was checked before reading");
        if space == Space::Sh && crate::heapprobe::on() {
            crate::heapprobe::note_sh(first, count, self.cur_packet);
        }
    }

    /// The AGC layout: guest memory holds `n` {offset, value} pairs.
    fn load_pairs(&mut self, space: Space, a: u64, n: u32) {
        let at = self.cur_packet;
        let empty = self.sealed_guard(at, ReaderGuard::LoadCount(n));
        let empty = self.reader_selector(at, sites::LOAD_PAIRS, empty, u64::from(n), "empty_register_load");
        if empty {
            return;
        }
        let command = self.reader_at(at);
        let bytes = 8 * u64::from(n);
        let carry = self.live.is_some();
        let mapped = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::LoadMapped(&*self.host, a, bytes));
        let mapped = self.reader_check(at, sites::LOAD_MAPPED, mapped, a, name::LOAD_PAIRS_UNREADABLE);
        let mapped = mapped && (!carry || a.checked_add(bytes).is_some());
        if !mapped && !carry {
            self.note_skip(name::LOAD_PAIRS_UNREADABLE);
            self.regs.unprove(space);
            self.what_if_pair_domain(at, space, n);
            return;
        }
        let ordered = if carry {
            let Some(ordered) = self.register_load_ordered(a, bytes, "load_pairs_wait_unproven") else { return };
            ordered
        } else {
            true
        };
        let visible = if carry {
            mapped && ordered && self.host.check_read(a, bytes, name::CPU_READ_SHADER_WRITTEN)
        } else {
            self.before_cpu_read(a, bytes)
        };
        let visible = self.sealed_guard(at, ReaderGuard::LoadVisible(visible));
        if !self.reader_check(at, sites::LOAD_VISIBLE, visible, a, "load_pairs_read_unproved") {
            if carry {
                self.carry_load_pairs(space, a, n, mapped, ordered);
                return;
            }
            self.regs.unprove(space);
            self.what_if_pair_domain(at, space, n);
            return;
        }
        // AGC emits a pointer and a pair count (`set_regs_indirect`). Snapshot that table once:
        // a live view reads volatile memory, and a saved page can have a submission-specific version.
        let versioned = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::LoadVersion(self.cpu_pages.as_deref(), a, 8 * u64::from(n)));
        self.reader_selector(at, sites::LOAD_VERSION, versioned, a, "saved_cpu_page_version");
        let mut pairs = std::mem::take(&mut self.load_pairs_scratch);
        pairs.clear();
        #[cfg(test)]
        let injected = <D::WhatIf as WhatIfPolicy>::ENABLED
            && (wiftrans4b1::take_reservation_failure() || fixtrreadb_fixtures::take_reservation_failure());
        #[cfg(not(test))]
        let injected = false;
        let amount = if injected { usize::MAX } else { n as usize };
        let reserved = self.sealed_guard(at, ReaderGuard::LoadReserve(&mut pairs, amount));
        if !self.reader_check(at, sites::LOAD_RESERVE, reserved, u64::from(n), "pair_scratch_reservation_failed") {
            self.load_pairs_scratch = pairs;
            self.load_pairs_without_scratch(space, a, n);
            return;
        }
        let view = (!versioned).then(|| self.host.view(a, 2 * n as u64)).flatten();
        let has_view = self.sealed_guard(at, ReaderGuard::LoadView(&view));
        self.reader_selector(at, sites::LOAD_VIEW, has_view, a, "read_register_pair_view");
        if has_view {
            let t = view.expect("sealed pair table view is present");
            pairs.extend((0..n as usize).map(|i| (t.get(2 * i), t.get(2 * i + 1))));
        } else {
            pairs.extend((0..n as u64).map(|i| (self.cpu_rd32(a + 8 * i), self.cpu_rd32(a + 8 * i + 4))));
        }
        let applied = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::LoadApply(&mut self.regs, space, &pairs));
        if !self.reader_check(at, sites::LOAD_REG_RANGE, applied, u64::from(n), name::REG_BEYOND_FILE) {
            self.note_skip_detail(name::REG_BEYOND_FILE, regdisp::BEYOND_FILE_PAIR_DETAIL);
        } else {
            let heap_probe = space == Space::Sh && crate::heapprobe::on();
            if self.reader_selector(at, sites::LOAD_HEAP_PROBE, heap_probe, a, "sample_shader_register_writes") {
                for &(offset, _) in &pairs {
                    crate::heapprobe::note_sh(offset & 0xFFFF, 1, self.cur_packet);
                }
            }
        }
        self.load_pairs_scratch = pairs;
    }

    #[cold]
    fn load_pairs_without_scratch(&mut self, space: Space, address: u64, count: u32) {
        if self.live.is_some() {
            // Reuse the already ordered and mapped table without a snapshot.
            self.carry_load_pairs(space, address, count, true, true);
        } else {
            self.note_skip(name::LOAD_PAIRS_UNREADABLE);
            self.regs.unprove(space);
        }
    }

    /// Only a publication timeout can leave an otherwise running queue with unproven ordering.
    fn register_load_order_result(&mut self, order: Result<(), Stop>, wait_reason: &'static str) -> Option<bool> {
        match order {
            Ok(()) => Some(true),
            Err(Stop(super::submit::name::WAIT_NATIVE_LABEL)) if !self.host.shutting_down() => {
                self.note_skip(wait_reason);
                Some(false)
            }
            Err(Stop(why)) => {
                self.stop(why, self.cur_packet);
                None
            }
        }
    }

    /// Use the game's current bytes for each available pair, including pairs with unproven visibility.
    /// Process in table order so a later write can replace both the value and proof of an earlier one.
    #[cold]
    fn carry_load_pairs(&mut self, space: Space, base: u64, count: u32, mapped: bool, ordered: bool) {
        let mut unproven = 0;
        let mut unreadable = 0;
        let mut beyond_file = false;
        let predicated = self.regs.unproven_writes;
        let heap_probe = space == Space::Sh && crate::heapprobe::on();
        for i in 0..u64::from(count) {
            let Some(end) = base.checked_add(8 * (i + 1)) else {
                unreadable += u64::from(count) - i;
                break;
            };
            let addr = end - 8;
            let pair_mapped = mapped || self.host.mapped(addr, 8);
            if !pair_mapped && !self.host.mapped(addr, 4) {
                unreadable += 1;
                continue;
            }
            let value_mapped = pair_mapped || self.host.mapped(addr + 4, 4);
            let proven = value_mapped && ordered && if pair_mapped {
                self.host.check_read(addr, 8, name::CPU_READ_SHADER_WRITTEN)
            } else {
                self.host.check_read(addr, 4, name::CPU_READ_SHADER_WRITTEN)
                    && self.host.check_read(addr + 4, 4, name::CPU_READ_SHADER_WRITTEN)
            };
            if value_mapped {
                unproven += u64::from(!proven);
            } else {
                unreadable += 1;
            }
            let offset = self.cpu_rd32(addr) & 0xffff;
            if offset as usize >= self.regs.register_count(space) {
                beyond_file = true;
                continue;
            }
            if !value_mapped {
                // The offset exists but the value cannot be read. Preserve the held value for draw carry.
                self.regs.unprove_range(space, offset, 1);
                continue;
            }
            let value = self.cpu_rd32(addr + 4);
            self.regs.unproven_writes = predicated || !proven;
            self.regs.set(space, offset, value);
            if heap_probe {
                crate::heapprobe::note_sh(offset, 1, self.cur_packet);
            }
        }
        self.regs.unproven_writes = predicated;
        self.skips.note_count("load_pairs_read_unproved", unproven);
        self.skips.note_count(name::LOAD_PAIRS_UNREADABLE, unreadable);
        if beyond_file {
            self.note_skip_detail(name::REG_BEYOND_FILE, regdisp::BEYOND_FILE_PAIR_DETAIL);
        }
    }

    #[inline(always)]
    fn what_if_pair_domain(&mut self, at: u64, space: Space, n: u32) {
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            let count = self.regs.register_count(space);
            let outcome = match count {
                0 => WhatIfOutcome::Assumed { pass: false, proof: "pairs_readable" },
                0x10000.. => WhatIfOutcome::Assumed { pass: true, proof: "pairs_readable" },
                _ => WhatIfOutcome::PairOffsets { pairs: n, last_register: count as u32 - 1 },
            };
            self.what_if_reader(at, TranslationCheck::Site(sites::LOAD_REG_RANGE), outcome, None, name::REG_BEYOND_FILE);
        }
    }

    /// The four context-state operations (0 clear, 1 push, 2 pop, 3 push then clear) of CLEAR_STATE and of the private CONTEXT_STATE packet.
    fn context_state(&mut self, cmd: u32, unknown: &'static str) {
        let writes_context = matches!(cmd, 0 | 3) || cmd == 2 && !self.ctx_stack.is_empty();
        let uncertain = self.regs.unproven_writes;
        let before = (self.live.is_some() && uncertain && writes_context)
            .then(|| (self.regs.ctx.clone(), self.regs.proof.clone()));
        match cmd {
            0 => self.regs.clear_context(),
            1 => self.ctx_stack.push(self.regs.save_context()),
            2 => match self.ctx_stack.pop() {
                Some(c) => self.regs.restore_context(c),
                None => {
                    self.note_skip(name::CONTEXT_POP_EMPTY);
                    if self.live.is_none() {
                        self.regs.unprove(Space::Ctx);
                    }
                }
            },
            3 => {
                self.ctx_stack.push(self.regs.save_context());
                self.regs.clear_context();
            }
            other => {
                self.note_skip_detail(unknown, other);
                if self.live.is_none() {
                    self.regs.unprove(Space::Ctx);
                }
            }
        }
        // A real clear or successful pop can change the entire context.
        // A push, empty pop or undefined command writes no context registers.
        if uncertain && self.live.is_none() {
            self.regs.unprove(Space::Ctx);
        } else if let Some((values, proof)) = before {
            let mut unproven = 0;
            for (i, value) in values.into_iter().enumerate() {
                let index = i as u32;
                if self.regs.proven(Space::Ctx, index)
                    && (value != self.regs.ctx[i] || !proof.test(Space::Ctx, index))
                {
                    self.regs.proof.unset(Space::Ctx, index);
                    unproven += 1;
                }
            }
            self.skips.note_count("context_state_write_unproven", unproven);
        }
    }

    /// The private BRANCH's control dword (`mode | func << 8`, `sceAgcCbBranch` writes `mode & 3` and `func & 7`). The compare function is the
    /// WAIT_REG_MEM function: PAL `ME_WAIT_REG_MEM_function_enum` defines 0 to 6 and no value 7 (`compare` has no answer for it): that packet refuses
    /// by name, no condition is read and neither buffer is taken. The mode bits (`ctl & 3`) have no public source of their own; the one meaning the same
    /// library gives its `mode` argument is `sceAgcDcbJump`'s (`jump` in `hle/libs/agc_cmd.rs`: bit 0 is the INDIRECT_BUFFER chain bit, PAL
    /// `PM4_PFP_INDIRECT_BUFFER` ordinal4 `chain` 20: 0 call, 1 chain). So mode 0 is the call-and-return walk, mode 1 the chain (the chosen buffer is
    /// continued in, nothing after the packet runs, counted `branch_mode_chain:1`), and mode 2 and 3, which that writer would mask to a bit, have no
    /// meaning: `branch_mode_undefined:<mode>`, nothing read or run. (Best evidence, not proof: the game's image calls `sceAgcCbBranch` nowhere.)
    /// Cost: two compares on the control dword already read; a count per mode 1 packet.
    fn branch_fields_defined(&mut self, ctl: u32) -> bool {
        let (func, mode) = ((ctl >> 8) & 7, ctl & 3);
        if func == BRANCH_FUNCTION_UNDEFINED {
            self.note_skip_detail(BRANCH_FUNCTION_UNMODELLED, func);
            return false;
        }
        if mode > 1 {
            self.note_skip_detail(name::BRANCH_MODE_UNDEFINED, mode);
            return false;
        }
        true
    }

    /// The private packets (`[NOP header, DS_MAGIC, op, args...]`).
    fn private(&mut self, operation: u32, h: u32, at: u64, n: u64, a: &dyn Fn(u64) -> u32) -> Flow {
        // Fewer arguments than the library writes for the operation: named `packet_payload_short` with `PRIVATE_DETAIL | operation`, not run.
        let fits = self.sealed_guard(at, ReaderGuard::PrivateSize(operation, n));
        if !self.reader_check(at, sites::PRIVATE_SIZE, fits, n, name::PACKET_PAYLOAD_SHORT) {
            self.note_skip_detail(name::PACKET_PAYLOAD_SHORT, pm4_min::PRIVATE_DETAIL | operation);
            return Flow::Next;
        }
        if <D::WhatIf as WhatIfPolicy>::ENABLED {
            self.reader_selector(at, sites::PRIVATE_RENDER_WAIT, operation == pop::WAIT_SAFE_FOR_RENDERING, n, "wait_safe_for_rendering");
        }
        use fixtrreadb::PrivateOperation;
        match self.sealed_private_op(at, operation) {
            PrivateOperation::Flip => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "flip", u64::from(operation));
                self.flip(n, a)
            }
            PrivateOperation::Wait => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "wait_safe_for_rendering", u64::from(operation));
                return self.wait_safe_for_rendering(a(0) as i32, a(1) as i32);
            }
            PrivateOperation::Workloads => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "workload_marker", u64::from(operation));
            }
            // Hardware LOD statistics (the title reads one entry per counter bank later): a live engine records the kernel that writes them from its
            // feedback buffer (`lodfeed`); every other reader has no such buffer and names the packet, as it always did.
            PrivateOperation::Lod => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "lod_stats", u64::from(operation));
                // `sceAgcDcbGetLodStats` writes exactly four arguments: buffer lo, hi, size, flags. Refuse either a short or a long packet
                // here so both lengths taint the interval and neither reads any payload words.
                let fits = self.sealed_guard(at, ReaderGuard::PrivateLodSize(n));
                if !self.reader_check(at, sites::LOD_SIZE, fits, n, super::lodfeed::packet_name::LENGTH) {
                    self.note_skip(super::lodfeed::packet_name::LENGTH);
                    if self.reader_selector(at, sites::PRIVATE_LOD_REFUSED_SINK, self.lod.is_some(), n, "lod_sink_interval_tainted") {
                        // The game asked for a report that is not made: the counts the next packet holds span more than one interval.
                        super::lodfeed::packet_refused();
                    }
                    return Flow::Next;
                }
                let buffer = addr64(a(0), a(1));
                let has_buffer = self.sealed_guard(at, ReaderGuard::PrivateLodBuffer(buffer));
                if self.reader_selector(at, sites::LOD_BUFFER, has_buffer, buffer, "lod_stats_buffer") {
                    self.reader_check(at, sites::LOD_ROUTE, self.lod.is_some(), buffer, name::LOD_STATS_NOT_WRITTEN);
                    match &self.lod {
                        Some(sink) => {
                            let result = sink.lod_stats(self.reader_at(at), buffer, a(2), a(3));
                            self.reader_check(at, sites::PRIVATE_LOD_OBSERVED, result.is_ok(), buffer, result.as_ref().err().copied().unwrap_or("-"));
                            if let Err(why) = result {
                                self.note_skip(why);
                            }
                        }
                        None => {
                            self.what_if_reader(at, TranslationCheck::Site(sites::PRIVATE_LOD_OBSERVED),
                                WhatIfOutcome::NotApplicable("live_lod_recorder_outside_replay"), Some(buffer), "-");
                            self.note_skip(name::LOD_STATS_NOT_WRITTEN);
                        }
                    }
                }
            }
            PrivateOperation::Context => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "context_state", u64::from(operation));
                self.context_state(a(0), name::CONTEXT_OP_UNKNOWN)
            }
            PrivateOperation::Reset => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "acb_reset", u64::from(operation));
                self.regs.clear_sh();
                self.graphics = None;
            }
            PrivateOperation::WriteMarker => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "write_marker", u64::from(operation));
                let push = self.sealed_guard(at, ReaderGuard::PrivatePush(operation));
                if self.reader_selector(at, sites::PUSH_MARKER, push, u64::from(operation), "push_marker") {
                    self.markers += 1;
                }
            }
            PrivateOperation::PopMarker => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "pop_marker", u64::from(operation));
                self.markers = self.markers.saturating_sub(1)
            }
            PrivateOperation::Branch => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "branch", u64::from(operation));
                let ctl = a(0);
                // The function 7 and mode 2 and 3 refuse under their own names (`branch_fields_defined`); then any other bit of the control word
                // or of a target word that no source defines (`pm4_min::branch_field_unmodelled`) is not run. Three compares.
                let defined = self.branch_fields_defined(ctl);
                let defined = self.sealed_guard(at, ReaderGuard::BranchFields(defined));
                if !self.reader_check(at, sites::BRANCH_FIELDS, defined, u64::from(ctl), "branch_control_field_undefined") {
                    return Flow::Next;
                }
                let defined = self.sealed_guard(at, ReaderGuard::BranchReserved(ctl, a(9), a(12)));
                if !self.reader_check(at, sites::BRANCH_RESERVED, defined, u64::from(ctl), name::PRIVATE_FIELD_UNMODELLED) {
                    self.note_skip_detail(name::PRIVATE_FIELD_UNMODELLED, operation);
                    return Flow::Next;
                }
                let cmp = addr64(a(1), a(2));
                let mask = addr64(a(3), a(4));
                let reference = addr64(a(5), a(6));
                let command = self.reader_at(at);
                let readable = Self::sealed_guard_at(&mut self.hook, command, ReaderGuard::BranchMapped(&*self.host, cmp));
                if !self.reader_check(at, sites::BRANCH_MAPPED, readable, cmp, name::BRANCH_CONDITION_UNREADABLE) {
                    self.note_skip(name::BRANCH_CONDITION_UNREADABLE);
                }
                let func = (ctl >> 8) & 7;
                if readable {
                    let visible = self.before_cpu_read(cmp, 8);
                    let visible = self.sealed_guard(at, ReaderGuard::BranchVisible(visible));
                    if !self.reader_check(at, sites::BRANCH_VISIBLE, visible, cmp, "branch_read_unproved") {
                        self.shadow_branch(at, ctl, mask, reference, a);
                        return Flow::Stop;
                    }
                } else {
                    self.shadow_branch(at, ctl, mask, reference, a);
                }
                let pass = if readable {
                    let word = self.cpu_rd64(cmp);
                    let pass = self.sealed_guard(at, ReaderGuard::BranchCompare(func, word & mask, reference & mask));
                    self.reader_selector(at, sites::BRANCH_COMPARE, pass, word, "agc_branch_true_target")
                } else {
                    false
                };
                let (lo, hi, s) = if pass { (a(7), a(8), a(9)) } else { (a(10), a(11), a(12)) };
                let target = addr64(lo, hi);
                let size = s & 0xF_FFFF;
                // Mode 1 is a chain (`branch_fields_defined`): the buffer is continued in and the words after this packet never run.
                let chain = self.sealed_guard(at, ReaderGuard::BranchChain(ctl));
                let has_target = if chain {
                    self.sealed_guard(at, ReaderGuard::BranchChainTarget(target, size))
                } else {
                    self.sealed_guard(at, ReaderGuard::BranchCallTarget(target, size))
                };
                if <D::WhatIf as WhatIfPolicy>::ENABLED && readable {
                    if chain {
                        self.reader_check(at, sites::BRANCH_CHAIN_TARGET, has_target, target, name::BRANCH_CHAIN_NO_TARGET);
                        self.reader_selector(at, sites::PRIVATE_BRANCH_NO_TARGET, !has_target, target, "stop_missing_chain_target");
                    } else {
                        self.reader_selector(at, sites::BRANCH_CALL_TARGET, has_target, target, "agc_branch_call");
                    }
                }
                if self.reader_selector(at, sites::BRANCH_CHAIN, chain, u64::from(ctl & 3), "agc_branch_chain") {
                    self.note_skip_detail(name::BRANCH_MODE_CHAIN, 1);
                    if has_target {
                        return Flow::Chain(target, size);
                    }
                    self.note_skip(name::BRANCH_CHAIN_NO_TARGET);
                    return Flow::Stop;
                }
                if has_target {
                    self.nested(target, size, at);
                }
            }
            PrivateOperation::MultiDraw => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "draw_index_multi_instanced", u64::from(operation));
                self.draw_multi_instanced(h, at, n, a)
            }
            PrivateOperation::Unmodelled => {
                self.reader_disposition(self.reader_at(at), sites::PRIVATE_OPCODE, "unmodelled", u64::from(operation));
                self.note_skip_detail(name::UNKNOWN_PRIVATE_PREFIX, operation)
            }
        }
        Flow::Next
    }
}

#[inline]
fn branch_target_present(target: u64, size: u32) -> bool {
    target != 0 && size != 0
}

pub(super) const DISPATCH_PACKET: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifcomp",
    owner: "compute.rs::observe_packet",
    check: "dispatch.packet_decode",
    part: "0",
    prerequisite: "dispatch packet identified",
};

#[inline(always)]
pub(super) fn decide_dispatch_packet<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    indirect: bool, predicated: bool, n: u64, word: &dyn Fn(u64) -> u32,
    bases_unknown: u8, dispatch_base: u64,
) -> Result<DispatchPacket, &'static str> {
    // AMD PAL PM4 DISPATCH_DIRECT: "dim_x", "dim_y", "dim_z", "dispatch_initiator".
    // PM4_MEC_DISPATCH_INDIRECT carries a full address. PM4_ME_DISPATCH_INDIRECT
    // carries "data_offset", relative to the dispatch SET_BASE.
    if !indirect {
        if n < 4 {
            return rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.short_direct", Err(refusal::PACKET_SHORT));
        }
        let packet = DispatchPacket { groups: Some([word(0), word(1), word(2)]), indirect: None, initiator: word(3), predicated };
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.direct", Ok(packet));
    }
    if n >= 3 {
        let range = GuestRange { base: addr64(word(0), word(1)), len: 12 };
        let packet = DispatchPacket { groups: None, indirect: Some(range), initiator: word(2), predicated };
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.indirect_address", Ok(packet));
    }
    if n < 2 {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.short_indirect", Err(refusal::PACKET_SHORT));
    }
    if bases_unknown & 2 != 0 {
        return rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.unknown_base", Err(refusal::SET_BASE_UNKNOWN));
    }
    let range = GuestRange { base: dispatch_base + u64::from(word(0)), len: 12 };
    let packet = DispatchPacket { groups: None, indirect: Some(range), initiator: word(1), predicated };
    rdna::decide!(P, evaluation, "wifcomp.dispatch.packet.indirect_offset", Ok(packet))
}

#[inline(always)]
pub(super) fn consume_dispatch_packet<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, packet: Result<DispatchPacket, &'static str>,
) -> Result<DispatchPacket, &'static str> {
    rdna::consume_decision!(P, evaluation, "wifcomp.dispatch.packet.use", packet)
}

#[inline(always)]
fn counted_dwords(count: u32) -> u64 {
    u64::from(count) + 2
}

/// PAL PM4_PFP_TYPE_3_HEADER supplies TYPE and COUNT. Captured type 0
/// packets use the same count width, type 2 is a one-word filler, and
/// CmdUtil::BuildNop uses the last type-3 count for a one-word NOP.
fn header_extent(header: u32) -> Option<u64> {
    match header >> 30 {
        1 => None,
        2 => Some(1),
        3 if header_only_nop(header) => Some(1),
        _ => Some(counted_dwords((header >> 16) & 0x3fff)),
    }
}

fn missing_header_extent_domain(bytes: u64) -> WhatIfOutcome {
    // TYPE exhausts four encodings. Ordinary COUNT is fourteen bits and
    // its extent grows monotonically, so one search covers every count.
    // Type 1 has no extent. Type 2 and the short NOP share the one-dword case.
    let (mut lo, mut hi) = (0, 0x4000);
    while lo < hi {
        let count = (lo + hi) / 2;
        if packet_extent(Some(counted_dwords(count)), bytes) == PacketExtent::Fits {
            lo = count + 1;
        } else {
            hi = count;
        }
    }
    WhatIfOutcome::PacketExtentDomain {
        counted_passes: lo as u16,
        single_fits: packet_extent(header_extent(2 << 30), bytes) == PacketExtent::Fits,
    }
}

/// AMD PAL CmdUtil::BuildNop uses count 0x3fff for the one-dword form.
#[inline]
fn header_only_nop(header: u32) -> bool {
    (header >> 16) & 0x3fff == 0x3fff
}

mod seal_boundaries;
pub(crate) use seal_boundaries::replay_live_only_proofs;

#[cfg(test)]
pub(crate) mod wiftrans4b1;

#[cfg(test)]
pub(crate) mod fixtrreadb_fixtures;

#[cfg(test)]
mod load_pair_visibility_tests {
    use super::*;
    use crate::gpu::native_frame::{
        drawlayer::{DrawKind, DrawRecord, State, answer},
        effects::{FlipInfo, LiveCp, SparseHost, StreamWords},
        regs::CTX_BASE,
    };
    use std::{ops::Range, time::Duration};

    const COMMAND: u64 = 0x1000;
    const DATA: u64 = 0x2000;

    struct PairHost {
        mem: SparseHost,
        unproven: Range<u64>,
        unmapped: Range<u64>,
    }

    fn overlaps(range: &Range<u64>, addr: u64, len: u64) -> bool {
        !range.is_empty() && addr < range.end && range.start < addr.saturating_add(len)
    }

    impl Host for PairHost {
        fn valid(&self, addr: u64, len: u64) -> bool { self.mem.valid(addr, len) }
        fn mapped(&self, addr: u64, len: u64) -> bool {
            self.mem.mapped(addr, len) && !overlaps(&self.unmapped, addr, len)
        }
        fn check_read(&self, addr: u64, len: u64, _: &'static str) -> bool {
            !overlaps(&self.unproven, addr, len)
        }
        fn rd32(&self, addr: u64) -> u32 {
            assert!(self.mapped(addr, 4), "read into the mapping gap");
            self.mem.rd32(addr)
        }
        fn rd64(&self, addr: u64) -> u64 { self.mem.rd64(addr) }
        fn wr32(&self, addr: u64, word: u32) { self.mem.wr32(addr, word) }
        fn wr64(&self, _: u64, _: u64) { unreachable!() }
        fn copy(&self, _: u64, _: u64, _: u64) { unreachable!() }
        fn clock(&self) -> u64 { 0 }
        fn shutting_down(&self) -> bool { false }
        fn eop(&self, _: u32) { unreachable!() }
        fn flip(&self, _: i32, _: i32, _: i64) -> Result<FlipInfo, i32> { unreachable!() }
        fn display_busy(&self, _: i32, _: i32) -> bool { false }
        fn note_flip(&self) -> u64 { 0 }
        fn pause(&self, _: u32) {}
        fn wait_budget(&self) -> Duration { Duration::ZERO }
    }

    impl LiveCp for PairHost {
        fn recording(&self) -> bool { false }
        fn stream_words(&self, _: At, _: &[(u64, u32)], _: Option<(u64, u64, bool)>) -> Result<StreamWords, Stop> { unreachable!() }
        fn cpu_words(&self, _: At, _: &[(u64, u32)], _: u64, _: bool) -> Result<(), &'static str> { unreachable!() }
        fn copy(&self, _: At, _: u64, _: u64, _: u64) -> Result<(), &'static str> { unreachable!() }
        fn fill(&self, _: At, _: u64, _: u32, _: u64) -> Result<(), &'static str> { unreachable!() }
    }

    fn fixture(words: &[u32], unproven: Range<u64>, unmapped: Range<u64>, carry: bool) -> Reader {
        let host = Arc::new(PairHost { mem: SparseHost::new(), unproven, unmapped });
        host.mem.put(DATA, words);
        let mut reader = Reader::new("load-pairs", 0, false, host.clone(), Default::default());
        if carry {
            reader.live = Some(host);
        }
        reader.regs.prove_all();
        reader
    }

    #[test]
    fn load_pair_visibility_live_preserves_available_pairs_in_all_three_files() {
        for (opcode, space) in [
            (op::LOAD_CONTEXT_REG_INDEX, Space::Ctx),
            (op::LOAD_SH_REG_INDEX, Space::Sh),
            (op::LOAD_UCONFIG_REG, Space::Uc),
        ] {
            let mut reader = fixture(&[0xffff_0001, u32::MAX, 2, 17, 3, 18], DATA + 12..DATA + 16, 0..0, true);
            let command = [
                3 << 30 | 2 << 16 | opcode << 8, DATA as u32, 0, 3,
                3 << 30 | 1 << 16 | op::SET_SH_REG << 8, 10, 42,
            ];
            for (i, &word) in command.iter().enumerate() {
                reader.host.wr32(COMMAND + i as u64 * 4, word);
            }
            reader.run(COMMAND, command.len() as u32);
            for (i, value, proven) in [(1, u32::MAX, true), (2, 17, false), (3, 18, true)] {
                assert_eq!(reader.regs.get(space, i), value);
                assert_eq!(reader.regs.proven(space, i), proven);
            }
            assert!(reader.regs.proven(space, 4));
            assert_eq!(reader.regs.get(Space::Sh, 10), 42);
            assert!(!reader.abandon);
            assert_eq!(reader.skips.count("load_pairs_read_unproved"), 1);
        }
    }

    #[test]
    fn load_pair_visibility_partial_mapping_keeps_later_pairs_and_held_values() {
        let mut reader = fixture(&[1, 11, 2, 22, 3, 33, 4, 44], 0..0, DATA + 12..DATA + 24, true);
        reader.regs.set(Space::Sh, 2, 99);
        reader.load_pairs(Space::Sh, DATA, 4);
        assert_eq!(reader.regs.get(Space::Sh, 1), 11);
        assert_eq!(reader.regs.get(Space::Sh, 2), 99);
        assert_eq!(reader.regs.get(Space::Sh, 3), 0);
        assert_eq!(reader.regs.get(Space::Sh, 4), 44);
        assert!(reader.regs.proven(Space::Sh, 1));
        assert!(!reader.regs.proven(Space::Sh, 2));
        assert!(reader.regs.proven(Space::Sh, 3));
        assert!(reader.regs.proven(Space::Sh, 4));
        assert_eq!(reader.skips.count(name::LOAD_PAIRS_UNREADABLE), 2);
        assert_eq!(reader.skips.count("load_pairs_read_unproved"), 0);
    }

    #[test]
    fn load_pair_visibility_overflow_counts_the_unreadable_tail() {
        let mut reader = fixture(&[], 0..0, 0..0, true);
        reader.load_pairs(Space::Sh, u64::MAX - 3, u32::MAX);
        assert_eq!(reader.skips.count(name::LOAD_PAIRS_UNREADABLE), u64::from(u32::MAX));
        assert!(reader.regs.proven(Space::Sh, 1));
        assert!(!reader.abandon);
    }

    #[test]
    fn load_pair_visibility_duplicate_offsets_follow_table_order_and_predication() {
        let words = [1, 11, 2, 22, 1, 33, 2, 44, u32::MAX, 55];
        for predicated in [false, true] {
            let mut reader = fixture(&words, DATA + 4..DATA + 8, 0..0, true);
            reader.regs.unproven_writes = predicated;
            reader.load_pairs(Space::Sh, DATA, 5);
            assert_eq!(reader.regs.get(Space::Sh, 1), 33);
            assert_eq!(reader.regs.get(Space::Sh, 2), 44);
            assert_eq!(reader.regs.proven(Space::Sh, 1), !predicated);
            assert_eq!(reader.regs.proven(Space::Sh, 2), !predicated);
            assert_eq!(reader.regs.unproven_writes, predicated);
            assert_eq!(reader.skips.count("load_pairs_read_unproved"), 1);
            assert_eq!(reader.skips.count(name::REG_BEYOND_FILE), 1);
        }
        let mut reader = fixture(&words, DATA + 24..DATA + 28, 0..0, true);
        reader.load_pairs(Space::Sh, DATA, 5);
        assert_eq!(reader.regs.get(Space::Sh, 2), 44);
        assert!(!reader.regs.proven(Space::Sh, 2));
    }

    #[test]
    fn load_pair_visibility_draw_answers_only_the_unproven_registers() {
        let xscale = (0x2843c - CTX_BASE) / 4;
        let yscale = (0x28444 - CTX_BASE) / 4;
        let mut reader = fixture(&[xscale, 123.0_f32.to_bits(), yscale, (-456.0_f32).to_bits()], DATA + 12..DATA + 16, 0..0, true);
        reader.load_pairs(Space::Ctx, DATA, 2);
        let mut state = State::default();
        state.set_viewport(0, 0, 1280, 720);
        state.note_viewport_flags(Some([0x8000_0000, 0x0000_8000]));
        let record = DrawRecord::new(1, 1, 1, DrawKind::Auto, COMMAND, 1, 4, 0, 3, 1, &state);
        let prepared = answer::regs_for(Some(&record), &reader.regs, op::DRAW_INDEX_AUTO, true).expect("record answers").expect("one register unproven");
        assert_eq!(prepared.answered, ["register_unwritten:PA_CL_VPORT_YSCALE"]);
        assert!(prepared.carried.is_empty());
        assert_eq!(prepared.regs.get(Space::Ctx, xscale), 123.0_f32.to_bits());
        assert_eq!(prepared.regs.get(Space::Ctx, yscale), (-360.0_f32).to_bits());
        let carried = answer::regs_for(None, &reader.regs, op::DRAW_INDEX_AUTO, true).expect("value carries").expect("one register unproven");
        assert_eq!(carried.carried, ["register_unwritten:PA_CL_VPORT_YSCALE"]);
        assert_eq!(carried.regs.get(Space::Ctx, yscale), (-456.0_f32).to_bits());
        assert!(!reader.regs.proven(Space::Ctx, yscale));
    }

    #[test]
    fn load_pair_visibility_strict_still_invalidates_the_file_on_a_failed_read() {
        for (unproven, unmapped, unreadable) in [(DATA + 8..DATA + 16, 0..0, 0), (0..0, DATA + 8..DATA + 16, 1)] {
            let mut reader = fixture(&[1, 55, 2, 66], unproven, unmapped, false);
            reader.regs.set(Space::Sh, 1, 99);
            reader.load_pairs(Space::Sh, DATA, 2);
            assert_eq!(reader.regs.get(Space::Sh, 1), 99);
            assert!(!reader.regs.proven(Space::Sh, 1));
            assert!(!reader.regs.proven(Space::Sh, 3));
            assert!(reader.regs.proven(Space::Ctx, 1));
            assert_eq!(reader.skips.count("load_pairs_read_unproved"), 0);
            assert_eq!(reader.skips.count(name::LOAD_PAIRS_UNREADABLE), unreadable);
        }
    }

    #[test]
    fn load_pair_visibility_visible_empty_and_invalid_loads_keep_their_answer() {
        for carry in [false, true] {
            let mut reader = fixture(&[1, 55, u32::MAX, 66], 0..0, 0..0, carry);
            reader.load_pairs(Space::Sh, u64::MAX, 0);
            assert!(reader.skips.is_empty());
            reader.load_pairs(Space::Sh, DATA, 1);
            assert_eq!(reader.regs.get(Space::Sh, 1), 55);
            assert!(reader.regs.proven(Space::Sh, 1));
            assert!(reader.skips.is_empty());
            reader.regs.set(Space::Sh, 1, 99);
            reader.load_pairs(Space::Sh, DATA, 2);
            assert_eq!(reader.regs.get(Space::Sh, 1), 99);
            assert!(reader.regs.proven(Space::Sh, 1));
            assert_eq!(reader.skips.count(name::REG_BEYOND_FILE), 1);
        }
    }

    #[test]
    fn load_pair_visibility_publication_timeout_carries_and_device_loss_stops() {
        use crate::gpu::native_frame::submit::name::{STOP_DEVICE_LOST, WAIT_NATIVE_LABEL};
        let mut reader = fixture(&[1, 55, 2, 66], 0..0, 0..0, true);
        let wait_reason = "load_pairs_wait_unproven";
        let ordered = reader.register_load_order_result(Err(Stop(WAIT_NATIVE_LABEL)), wait_reason).expect("queue still running");
        reader.carry_load_pairs(Space::Sh, DATA, 2, true, ordered);
        assert_eq!(reader.regs.get(Space::Sh, 1), 55);
        assert_eq!(reader.regs.get(Space::Sh, 2), 66);
        assert!(!reader.regs.proven(Space::Sh, 1));
        assert!(!reader.regs.proven(Space::Sh, 2));
        assert!(reader.regs.proven(Space::Sh, 3));
        assert_eq!(reader.skips.count("load_pairs_wait_unproven"), 1);
        assert_eq!(reader.skips.count("load_pairs_read_unproved"), 2);
        assert!(!reader.abandon);
        assert_eq!(reader.register_load_order_result(Err(Stop(STOP_DEVICE_LOST)), wait_reason), None);
        assert!(reader.abandon);
        assert_eq!(reader.stops, [STOP_DEVICE_LOST]);
    }

    fn run_register_packet(reader: &mut Reader, opcode: u32, flags: u32, payload: &[u32]) {
        let header = 3 << 30 | (payload.len() as u32 - 1) << 16 | opcode << 8 | flags;
        for (i, word) in std::iter::once(header).chain(payload.iter().copied()).enumerate() {
            reader.host.wr32(COMMAND + 4 * i as u64, word);
        }
        reader.run(COMMAND, payload.len() as u32 + 1);
        assert!(!reader.abandon);
    }

    #[test]
    fn rl2_contiguous_carries_mapped_words_and_preserves_strict_replay() {
        for live in [false, true] {
            let mut reader = fixture(&[11, 22, 33, 44], DATA + 4..DATA + 8, DATA + 8..DATA + 12, live);
            reader.regs.set(Space::Sh, 3, 99);
            run_register_packet(&mut reader, op::LOAD_SH_REG_INDEX, 0, &[DATA as u32, 0, 1, 4]);
            assert_eq!(reader.regs.get(Space::Sh, 1), if live { 11 } else { 0 });
            assert_eq!(reader.regs.get(Space::Sh, 2), if live { 22 } else { 0 });
            assert_eq!(reader.regs.get(Space::Sh, 3), 99);
            assert_eq!(reader.regs.get(Space::Sh, 4), if live { 44 } else { 0 });
            assert_eq!(reader.regs.proven(Space::Sh, 1), live);
            assert!(!reader.regs.proven(Space::Sh, 2));
            assert!(!reader.regs.proven(Space::Sh, 3));
            assert_eq!(reader.regs.proven(Space::Sh, 4), live);
            assert!(reader.regs.proven(Space::Sh, 5));
            assert_eq!(reader.skips.count(REGISTER_LOAD_UNPROVEN), u64::from(live));
            assert_eq!(reader.skips.count(REGISTER_LOAD_UNREADABLE), 1);
        }
    }

    #[test]
    fn rl2_contiguous_visible_runs_keep_values_and_bounds() {
        for (opcode, space) in [(op::LOAD_CONTEXT_REG_INDEX, Space::Ctx), (op::LOAD_SH_REG_INDEX, Space::Sh), (op::LOAD_UCONFIG_REG, Space::Uc)] {
            for live in [false, true] {
                let mut reader = fixture(&[11, u32::MAX, 33], 0..0, 0..0, live);
                run_register_packet(&mut reader, opcode, 0, &[DATA as u32, 0, 2, 3]);
                assert_eq!(reader.regs.get(space, 2), 11);
                assert_eq!(reader.regs.get(space, 3), u32::MAX);
                assert_eq!(reader.regs.get(space, 4), 33);
                assert!(reader.regs.proven(space, 2));
                assert!(reader.regs.proven(space, 4));
                let first = reader.regs.register_count(space) as u32 - 1;
                run_register_packet(&mut reader, opcode, 0, &[DATA as u32, 0, first, 2]);
                assert_eq!(reader.regs.get(space, first), 0);
                assert!(reader.regs.proven(space, first));
                assert_eq!(reader.skips.count(name::REG_BEYOND_FILE), 1);
            }
        }
    }

    #[test]
    fn rl2_pair_reservation_fallback_walks_in_order_without_scratch() {
        for live in [false, true] {
            let mut reader = fixture(&[0x1234_0001, 11, 2, 22, 1, 33], 0..0, 0..0, live);
            reader.regs.set(Space::Sh, 1, 99);
            reader.load_pairs_without_scratch(Space::Sh, DATA, 3);
            assert_eq!(reader.regs.get(Space::Sh, 1), if live { 33 } else { 99 });
            assert_eq!(reader.regs.get(Space::Sh, 2), if live { 22 } else { 0 });
            assert_eq!(reader.regs.proven(Space::Sh, 1), live);
            assert_eq!(reader.regs.proven(Space::Sh, 3), live);
            assert!(reader.load_pairs_scratch.is_empty());
            assert_eq!(reader.skips.count(name::LOAD_PAIRS_UNREADABLE), u64::from(!live));
        }
    }

    #[test]
    fn rl2_pal_plain_loads_walk_each_range_and_accept_empty_ranges() {
        for (opcode, space) in [(op::LOAD_CONTEXT_REG, Space::Ctx), (op::LOAD_SH_REG, Space::Sh), (op::LOAD_UCONFIG_REG, Space::Uc)] {
            let mut reader = fixture(&[11, 22, 33], 0..0, 0..0, true);
            run_register_packet(&mut reader, opcode, 0, &[DATA as u32, 0, 1, 2, 6, 0, 4, 1]);
            assert_eq!(reader.regs.get(space, 1), 11);
            assert_eq!(reader.regs.get(space, 2), 22);
            assert_eq!(reader.regs.get(space, 4), 33);
            assert_eq!(reader.regs.get(space, 6), 0);
            assert!(reader.regs.proven(space, 4));
            assert!(reader.regs.proven(space, 6));
        }
    }

    #[test]
    fn rl2_pal_offset_modes_use_each_shader_types_set_base() {
        let mut reader = fixture(&[0, 0, 6, 77, 9, 88], 0..0, 0..0, true);
        run_register_packet(&mut reader, op::SET_BASE, 0, &[4, DATA as u32, 0]);
        run_register_packet(&mut reader, op::SET_BASE, 2, &[4, DATA as u32 + 8, 0]);
        run_register_packet(&mut reader, op::LOAD_CONTEXT_REG_INDEX, 0, &[1, 8, 3, 2]);
        run_register_packet(&mut reader, op::LOAD_SH_REG_INDEX, 2, &[1, 8, 7, 2]);
        run_register_packet(&mut reader, LOAD_UCONFIG_REG_INDEX, 0, &[1, 8, 1 << 31, 2]);
        assert_eq!(reader.regs.get(Space::Ctx, 3), 6);
        assert_eq!(reader.regs.get(Space::Ctx, 4), 77);
        assert_eq!(reader.regs.get(Space::Sh, 7), 9);
        assert_eq!(reader.regs.get(Space::Sh, 8), 88);
        assert_eq!(reader.regs.get(Space::Uc, 6), 77);
        assert_eq!(reader.regs.get(Space::Uc, 9), 88);
        assert_eq!(reader.bases_unknown, 0);
        assert_eq!(reader.skips.count(name::SET_BASE_UNKNOWN), 0);
    }

    #[test]
    fn rl2_pal_indirect_address_keeps_bytes_and_propagates_pointer_proof() {
        for (compute, format) in [(false, 4), (true, 1 << 31)] {
            let mut reader = fixture(&[DATA as u32 + 8, 0, 6, 77, 9, 88], DATA..DATA + 4, 0..0, true);
            reader.compute = compute;
            run_register_packet(&mut reader, op::LOAD_SH_REG_INDEX, u32::from(compute) << 1, &[DATA as u32 | 2, 0, format, 2]);
            let indices = if compute { [6, 9] } else { [4, 5] };
            let expected = if compute { [77, 88] } else { [6, 77] };
            for (index, value) in indices.into_iter().zip(expected) {
                assert_eq!(reader.regs.get(Space::Sh, index), value);
                assert!(!reader.regs.proven(Space::Sh, index));
            }
            assert!(reader.regs.proven(Space::Sh, 10));
            assert_eq!(reader.skips.count("load_register_pointer_unproven"), 1);
            let reason = if compute { "load_pairs_read_unproved" } else { REGISTER_LOAD_UNPROVEN };
            assert_eq!(reader.skips.count(reason), 2);
        }
    }

    #[test]
    fn rl2_pal_direct_pairs_use_table_offsets_and_last_write() {
        for (opcode, space) in [
            (op::LOAD_CONTEXT_REG_INDEX, Space::Ctx), (op::LOAD_SH_REG_INDEX, Space::Sh), (LOAD_UCONFIG_REG_INDEX, Space::Uc),
        ] {
            let mut reader = fixture(&[1, 55, 3, 66, 1, 88], DATA + 4..DATA + 8, 0..0, true);
            run_register_packet(&mut reader, opcode, 0, &[DATA as u32, 0xbeef_0000, 1 << 31, 3]);
            assert_eq!(reader.regs.get(space, 1), 88);
            assert_eq!(reader.regs.get(space, 3), 66);
            assert!(reader.regs.proven(space, 1));
            assert!(reader.regs.proven(space, 3));
            assert_eq!(reader.skips.count("load_pairs_read_unproved"), 1);
        }
    }

    #[test]
    fn rl2_missing_pointer_or_base_changes_only_known_destinations() {
        let mut reader = fixture(&[DATA as u32 + 9, 0], 0..0, 0..0, true);
        reader.regs.set(Space::Sh, 7, 88);
        run_register_packet(&mut reader, op::LOAD_SH_REG_INDEX, 0, &[DATA as u32 | 2, 0, 7, 1]);
        run_register_packet(&mut reader, op::LOAD_SH_REG_INDEX, 0, &[1, 0, 1 << 31, 2]);
        assert_eq!(reader.regs.get(Space::Sh, 7), 88);
        assert!(!reader.regs.proven(Space::Sh, 7));
        assert!(reader.regs.proven(Space::Sh, 8));
        assert_eq!(reader.skips.count("load_register_pointer_unaligned"), 1);
        assert_eq!(reader.skips.count("load_register_base_unset"), 1);
        assert_eq!(reader.skips.count(REGISTER_LOAD_UNREADABLE), 1);
        assert_eq!(reader.skips.count(name::LOAD_PAIRS_UNREADABLE), 2);
    }

    #[test]
    fn rl2_reserved_load_layouts_and_selectors_leave_other_work_intact() {
        let mut reader = fixture(&[11, 22, 33, 44], 0..0, 0..0, true);
        for (opcode, args) in [
            (op::LOAD_SH_REG_INDEX, vec![DATA as u32 | 3, 0, 1, 1]),
            (op::LOAD_SH_REG_INDEX, vec![DATA as u32 | 3, 0, 1]),
            (op::LOAD_CONTEXT_REG_INDEX, vec![DATA as u32 | 2, 0, 1, 1]),
            (LOAD_UCONFIG_REG_INDEX, vec![DATA as u32 | 2, 0, 1, 1]),
            (op::LOAD_SH_REG_INDEX, vec![DATA as u32, 0, 1 | 1 << 16, 1]),
            (op::LOAD_SH_REG_INDEX, vec![DATA as u32, 0, 1, 1 << 14]),
            (op::LOAD_UCONFIG_REG, vec![DATA as u32, 0, 1, 2, 3]),
        ] {
            run_register_packet(&mut reader, opcode, 0, &args);
        }
        for space in [Space::Sh, Space::Ctx, Space::Uc] {
            assert!(reader.regs.proven(space, 1));
            assert_eq!(reader.regs.get(space, 1), 0);
        }
        assert_eq!(reader.skips.count(name::LOAD_PACKET_INDEX_UNMODELLED), 4);
        assert_eq!(reader.skips.count(name::LOAD_PACKET_LAYOUT_UNMODELLED), 3);
        run_register_packet(&mut reader, op::SET_SH_REG, 0, &[1, 99]);
        assert_eq!(reader.regs.get(Space::Sh, 1), 99);
    }

    #[test]
    fn rl2_context_control_enables_preserve_queue_state_until_explicit_load() {
        let mut reader = fixture(&[66], 0..0, 0..0, true);
        let enables = 1 << 31 | 1 | 1 << 1 | 1 << 15 | 1 << 16 | 1 << 24;
        for (load, shadow) in [(0, 0), (enables, 0), (0, enables), (enables, enables)] {
            run_register_packet(&mut reader, op::CONTEXT_CONTROL, 0, &[load, shadow]);
            for space in [Space::Ctx, Space::Sh, Space::Uc] {
                assert!(reader.regs.proven(space, 1));
                assert_eq!(reader.regs.get(space, 1), 0);
            }
        }
        run_register_packet(&mut reader, op::CONTEXT_CONTROL, 0, &[1 << 31 | 1 << 28, 0]);
        run_register_packet(&mut reader, op::CONTEXT_CONTROL, 0, &[1 << 30, 0]);
        assert_eq!(reader.skips.count("context_control_ce_ram_unmodelled"), 1);
        assert_eq!(reader.skips.count(name::CONTEXT_CONTROL_BITS_UNMODELLED), 1);
        run_register_packet(&mut reader, op::LOAD_CONTEXT_REG, 0, &[DATA as u32, 0, 1, 1]);
        assert_eq!(reader.regs.get(Space::Ctx, 1), 66);
        assert!(reader.regs.proven(Space::Ctx, 1));
        assert!(reader.regs.proven(Space::Sh, 1));
    }

    #[test]
    fn rl2_indexed_sets_carry_defined_sh_words_leave_reserved_modes_unchanged() {
        let mut reader = fixture(&[], 0..0, 0..0, true);
        run_register_packet(&mut reader, op::SET_SH_REG_INDEX, 0, &[1, 11]);
        run_register_packet(&mut reader, op::SET_SH_REG_INDEX, 0, &[3 << 28 | 2, 22]);
        assert_eq!(reader.regs.get(Space::Sh, 1), 11);
        assert_eq!(reader.regs.get(Space::Sh, 2), 22);
        assert!(reader.regs.proven(Space::Sh, 1));
        assert!(!reader.regs.proven(Space::Sh, 2));
        assert_eq!(reader.skips.count("set_sh_cu_mask_unproven"), 1);
        reader.compute = true;
        run_register_packet(&mut reader, op::SET_SH_REG_INDEX, 2, &[1 << 28 | 31 << 23 | 3, 33]);
        assert_eq!(reader.regs.get(Space::Sh, 3), 33);
        assert!(!reader.regs.proven(Space::Sh, 3));
        assert_eq!(reader.skips.count("set_sh_vmid_unproven"), 1);
        for mode in (2..16).filter(|&mode| mode != 3) {
            run_register_packet(&mut reader, op::SET_SH_REG_INDEX, 2, &[mode << 28 | 1, 99]);
        }
        assert_eq!(reader.regs.get(Space::Sh, 1), 11);
        assert!(reader.regs.proven(Space::Sh, 1));
        assert_eq!(reader.skips.count(name::REG_INDEX_UNMODELLED), 13);
        run_register_packet(&mut reader, op::SET_CONTEXT_REG_INDEX, 0, &[1, 444]);
        assert_eq!(reader.regs.get(Space::Ctx, 1), 0);
        assert!(reader.regs.proven(Space::Ctx, 1));
    }

    #[test]
    fn rl2_uconfig_index_type_instances_and_reserved_indices_keep_their_own_state() {
        let mut reader = fixture(&[], 0..0, 0..0, true);
        run_register_packet(&mut reader, op::SET_UCONFIG_REG_INDEX, 0, &[1, 44]);
        run_register_packet(&mut reader, op::SET_UCONFIG_REG_INDEX, 0, &[2 << 28 | REG_VGT_INDEX_TYPE, 1]);
        run_register_packet(&mut reader, op::SET_UCONFIG_REG_INDEX, 0, &[3 << 28 | 0x24d, 7]);
        for index in (1..16).filter(|&index| !matches!(index, 2 | 3)) {
            run_register_packet(&mut reader, op::SET_UCONFIG_REG_INDEX, 0, &[index << 28 | 1, 999]);
        }
        assert_eq!(reader.regs.get(Space::Uc, 1), 44);
        assert_eq!(reader.regs.get(Space::Uc, REG_VGT_INDEX_TYPE), 1);
        assert_eq!(reader.num_instances, 7);
        assert!(reader.regs.proven(Space::Uc, 1));
        assert_eq!(reader.skips.count(name::REG_INDEX_UNMODELLED), 13);
    }

    #[test]
    fn rl2_shader_offset_keeps_held_value_and_unrelated_proof() {
        for live in [false, true] {
            let mut reader = fixture(&[], 0..0, 0..0, live);
            for mode in 0..4 {
                reader.regs.set(Space::Sh, 1, 55);
                run_register_packet(&mut reader, op::SET_SH_REG_OFFSET, 0, &[mode << 30 | 1, 0, 0]);
                assert_eq!(reader.regs.get(Space::Sh, 1), 55);
                assert_eq!(reader.regs.proven(Space::Sh, 1), live && mode == 3);
                assert_eq!(reader.regs.proven(Space::Sh, 2), live);
                assert!(reader.regs.proven(Space::Ctx, 1));
            }
        }
    }

    #[test]
    fn rl2_context_stack_restores_saved_values_and_ignores_empty_or_unknown_ops() {
        let mut reader = fixture(&[], 0..0, 0..0, true);
        reader.regs.set(Space::Ctx, 1, 55);
        reader.regs.unprove_range(Space::Ctx, 1, 1);
        for command in [1, 3] {
            run_register_packet(&mut reader, op::CLEAR_STATE, 0, &[command]);
            reader.regs.set(Space::Ctx, 1, 99);
            run_register_packet(&mut reader, op::CLEAR_STATE, 0, &[2]);
            assert_eq!(reader.regs.get(Space::Ctx, 1), 55);
            assert!(!reader.regs.proven(Space::Ctx, 1));
        }
        reader.regs.set(Space::Ctx, 1, 77);
        for command in 2..16 {
            if command != 3 {
                run_register_packet(&mut reader, op::CLEAR_STATE, 0, &[command]);
            }
        }
        assert_eq!(reader.regs.get(Space::Ctx, 1), 77);
        assert!(reader.regs.proven(Space::Ctx, 1));
        assert!(reader.regs.proven(Space::Sh, 1));
        assert!(reader.ctx_stack.is_empty());
        assert_eq!(reader.skips.count(name::CONTEXT_POP_EMPTY), 1);
        assert_eq!(reader.skips.count(name::CLEAR_STATE_CMD_UNKNOWN), 12);
    }

    #[test]
    fn rl2_private_context_and_predicated_stack_writes_keep_independent_proof() {
        let mut reader = fixture(&[], 0..0, 0..0, true);
        reader.regs.set(Space::Ctx, 1, 55);
        let mut push = [0; 26];
        push[..3].copy_from_slice(&[DS_MAGIC, pop::CONTEXT_STATE, 1]);
        run_register_packet(&mut reader, op::NOP, 0, &push);
        assert_eq!(reader.ctx_stack.len(), 1);
        reader.regs.set(Space::Ctx, 1, 99);
        reader.regs.unproven_writes = true;
        reader.context_state(1, name::CONTEXT_OP_UNKNOWN);
        assert!(reader.regs.proven(Space::Ctx, 1));
        reader.context_state(2, name::CONTEXT_OP_UNKNOWN);
        assert!(reader.regs.proven(Space::Ctx, 1));
        reader.context_state(2, name::CONTEXT_OP_UNKNOWN);
        assert_eq!(reader.regs.get(Space::Ctx, 1), 55);
        assert!(!reader.regs.proven(Space::Ctx, 1));
        assert!(reader.regs.proven(Space::Ctx, 2));
        assert!(reader.regs.proven(Space::Sh, 1));
        assert_eq!(reader.skips.count("context_state_write_unproven"), 1);
        reader.regs.unproven_writes = false;
        run_register_packet(&mut reader, op::CLEAR_STATE, 0, &[0]);
        assert!(reader.regs.proven(Space::Sh, 1));
    }
}
